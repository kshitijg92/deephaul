"""Standalone learned DeepHaul policy. No environment, teacher, or planner imports."""
from pathlib import Path
import importlib.util
import numpy as np
import torch

class Policy:
    def __init__(self, submission_dir: str):
        root = Path(submission_dir)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        ck = torch.load(root / 'weights.pt', map_location='cpu', weights_only=False)
        cfg = ck['config']
        spec = importlib.util.spec_from_file_location('_deephaul_submission_network', root / cfg.get('network_file','network.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if cfg.get('architecture', 'base') == 'base':
            self.net = mod.Agent(cfg['n_scalar'], scale=cfg.get('scale', 1))
        else:
            self.net = mod.Network(cfg['n_scalar'], config=cfg.get('network', {}))
        self.net.load_state_dict(ck['model'])
        self.net.to(self.device).eval()
        self.temperature = float(cfg.get('temperature', 1.0))
        self.rng = torch.Generator(device=self.device).manual_seed(8713)
        self._graph = None
        self._graph_inputs = None
        self._graph_outputs = None
        # A graph replays the same learned tensor operations. The newer spatial
        # encoder keeps its fixed constants on-device so capture needs no CPU
        # transfers. Older/recurrent models retain their ordinary forward path.
        self._use_graph = (self.device.type == 'cuda'
                           and cfg.get('architecture') == 'spatial'
                           and hasattr(self.net, 'shield_levels')
                           and bool(cfg.get('cuda_graph', True)))
        self.reset()

    @torch.inference_mode()
    def reset(self) -> None:
        self.visits = np.zeros((120,32),np.uint8)
        self.last_pos = None
        self.prev_action = -1
        self.hidden = self.net.init_hidden(1,self.device) if getattr(self.net,'recurrent',False) else None
        if self._graph_inputs is not None:
            for tensor in self._graph_inputs: tensor.zero_()
            self._graph_inputs[2].fill_(-1)
            for tensor in self._graph_outputs: tensor.zero_()

    def _spatial_forward(self, mp, sc, previous):
        if not self._use_graph:
            return self.net(mp, sc, prev_action=previous)
        if self._graph is None:
            self._graph_inputs = (mp.clone(), sc.clone(), previous.clone())
            inputs = self._graph_inputs
            warmup = torch.cuda.Stream(device=self.device)
            warmup.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(warmup):
                for _ in range(3):
                    self.net(inputs[0], inputs[1], prev_action=inputs[2])
            torch.cuda.current_stream(self.device).wait_stream(warmup)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._graph_outputs = self.net(inputs[0], inputs[1], prev_action=inputs[2])
            self._graph.replay()
        else:
            for destination, values in zip(self._graph_inputs, (mp, sc, previous)):
                destination.copy_(values)
            self._graph.replay()
        return self._graph_outputs

    @torch.inference_mode()
    def act(self, map_obs, scal_obs, mask) -> int:
        observed = np.asarray(map_obs)
        if getattr(self.net,'use_visits',False):
            pos = (int(round(float(scal_obs[0])*31)),int(round(float(scal_obs[1])*119)))
            if pos != self.last_pos:
                self.visits[pos[1],pos[0]] = min(255,int(self.visits[pos[1],pos[0]])+1)
            self.last_pos = pos
            observed = np.concatenate((observed,self.visits[None]),axis=0)
        mp = torch.as_tensor(observed, device=self.device).unsqueeze(0)
        sc = torch.as_tensor(np.asarray(scal_obs), device=self.device).unsqueeze(0)
        mk = torch.as_tensor(np.asarray(mask), device=self.device, dtype=torch.bool).unsqueeze(0)
        if getattr(self.net,'recurrent',False):
            logits, _, self.hidden = self.net.step(mp,sc,self.hidden,prev_action=torch.tensor([self.prev_action],device=self.device))
        elif hasattr(self.net,'forward_aux'):
            logits, _ = self._spatial_forward(mp,sc,torch.tensor([self.prev_action],device=self.device))
        else:
            logits, _ = self.net(mp, sc)
        logits = logits.masked_fill(~mk, -1e9)
        if self.temperature <= 0:
            action = int(logits.argmax(-1).item())
        else:
            probs = (logits / self.temperature).softmax(-1)
            action = int(torch.multinomial(probs, 1, generator=self.rng).item())
        self.prev_action = action
        return action
