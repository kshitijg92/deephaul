"""Standalone neural DeepHaul policy; inference uses observation arrays only.

The encoder preserves the entire public map at full resolution and uses a
scalar-conditioned U-Net to communicate distant map information to the rig.
An egocentric branch preserves precise local geometry. There is no search,
path planning, state machine, or action rule in this module.

``Network.forward(map, scalars, mask=None)`` returns policy logits and value.
``forward_aux`` additionally returns a goal heatmap and eight intent logits,
which may be supervised with teacher-only labels. A fifth map channel may
contain counts of previously visited positions; it is optional and defaults
to zero. Previous action inputs are opt-in through the configuration.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


H, W, N_TCODE, N_OCODE, TABLE_LEN = 120, 32, 13, 7, 53


def _norm(channels):
    return nn.GroupNorm(8, channels)


class Residual(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            _norm(channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            _norm(channels),
        )

    def forward(self, x):
        return F.silu(x + self.net(x))


class DecoderRefinement(nn.Module):
    """Preactivation local mixing with an exactly identity initialization."""
    def __init__(self,channels,separable=False):
        super().__init__()
        self.norm1=_norm(channels)
        self.conv1=nn.Conv2d(channels,channels,3,padding=1,groups=channels if separable else 1,bias=False)
        self.norm2=_norm(channels)
        self.conv2=nn.Conv2d(channels,channels,1 if separable else 3,padding=0 if separable else 1,bias=False)
        nn.init.zeros_(self.conv2.weight)

    def forward(self,x):
        residual=self.conv1(F.silu(self.norm1(x)))
        residual=self.conv2(F.silu(self.norm2(residual)))
        # A post-add activation would change the original decoder at zero.
        return x+residual


class EncoderAttentionBlock(nn.Module):
    """Global learned token mixing, initialized as exactly the identity."""
    def __init__(self,channels,heads=4,expansion=2):
        super().__init__()
        if channels%heads:raise ValueError('attention channels must divide into heads')
        self.channels,self.heads=channels,heads
        self.norm1=nn.LayerNorm(channels)
        self.qkv=nn.Linear(channels,3*channels)
        self.projection=nn.Linear(channels,channels)
        self.norm2=nn.LayerNorm(channels)
        self.ffn=nn.Sequential(nn.Linear(channels,channels*expansion),nn.GELU(approximate='tanh'),
                               nn.Linear(channels*expansion,channels))
        nn.init.zeros_(self.projection.weight);nn.init.zeros_(self.projection.bias)
        nn.init.zeros_(self.ffn[-1].weight);nn.init.zeros_(self.ffn[-1].bias)

    def forward(self,x):
        batch,channels,height,width=x.shape;tokens=x.flatten(2).transpose(1,2)
        qkv=self.qkv(self.norm1(tokens)).reshape(batch,height*width,3,self.heads,channels//self.heads)
        query,key,value=qkv.permute(2,0,3,1,4).unbind(0)
        mixed=F.scaled_dot_product_attention(query,key,value,dropout_p=0.,is_causal=False)
        mixed=mixed.transpose(1,2).reshape(batch,height*width,channels)
        tokens=tokens+self.projection(mixed)
        tokens=tokens+self.ffn(self.norm2(tokens))
        # Preserve NCHW layout too: a channels-last residual would select
        # different downstream convolution kernels even when all new outputs0.
        return tokens.transpose(1,2).reshape(batch,channels,height,width).contiguous()


class SourceConditionedRoute(nn.Module):
    """Learned source-context residual, broadcast to each destination feature."""
    def __init__(self,channels,width=64):
        super().__init__()
        self.context=nn.Linear(256,width)
        self.target=nn.Conv2d(channels,width,1)
        self.output=nn.Conv2d(width,4,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,z,crop_feature,global_feature):
        source=self.context(torch.cat((crop_feature,global_feature),1))
        mixed=F.silu(self.target(z)+source[:,:,None,None])
        return self.output(mixed)


class Down(nn.Module):
    def __init__(self, c_in, c_out, residuals=0):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride=2, padding=1, bias=False),
                                 _norm(c_out), nn.SiLU(),
                                 *[Residual(c_out) for _ in range(residuals)])

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, c_in, c_skip, c_out, residuals=0):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c_in + c_skip, c_out, 1, bias=False),
                                 _norm(c_out), nn.SiLU(),
                                 *[Residual(c_out) for _ in range(residuals)])

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        return self.net(torch.cat((x, skip), 1))


class GatedRouteResidual(nn.Module):
    """Learned state-dependent correction, with an exactly zero initial output."""
    def __init__(self,width,n_actions,use_route):
        super().__init__()
        self.use_route=bool(use_route)
        self.gate=nn.Linear(width,1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        if self.use_route:
            self.projection=nn.Linear(4,n_actions,bias=False)
            nn.init.zeros_(self.projection.weight)
        else:
            self.bias=nn.Parameter(torch.zeros(n_actions))

    def forward(self,features,hidden):
        direction=(self.projection(features[:,-4:]-.25) if self.use_route else self.bias[None])
        return self.gate(hidden).sigmoid()*direction


class Network(nn.Module):
    """A feed-forward learned actor, with optional observation-history inputs.

    Config keys: ``channels`` (default [24,32,48,64,96]), ``width`` (256),
    ``use_prev_action`` (False), ``use_visits`` (False), ``intent_classes`` (8),
    ``goal_attention`` (False), ``route_cost_attention`` (False),
    ``source_conditioned_route`` (False). Goal attention softly pools the learned goal
    map into actor inputs; it never selects a hard goal or plans a route.
    Masking is optional in forward; ``masked`` is also provided for the same
    calling convention as the existing rl.model.Agent.
    """
    recurrent = False

    def __init__(self, n_scalar=180, n_actions=44, config=None):
        super().__init__()
        self.config = dict(config or {})
        self.n_scalar, self.n_actions = int(n_scalar), int(n_actions)
        self.S = self.n_scalar
        self.use_prev_action = bool(self.config.get("use_prev_action", False))
        self.use_visits = bool(self.config.get("use_visits", False))
        self.goal_attention = bool(self.config.get("goal_attention", False))
        self.route_attention = bool(self.config.get("route_attention", False))
        self.source_conditioned_route = bool(self.config.get('source_conditioned_route',False))
        if self.source_conditioned_route and not self.route_attention:
            raise ValueError('source-conditioned route head requires route_attention')
        self.route_cost_attention = bool(self.config.get("route_cost_attention", False))
        self.action_residual_enabled = bool(self.config.get('action_residual',False))
        self.action_residual_use_route = bool(self.config.get('action_residual_use_route',True))
        self.action_residual_kind = self.config.get('action_residual_kind','mlp')
        if self.action_residual_kind not in ('mlp','gated_route','gated_bias'):
            raise ValueError('unknown learned action residual kind')
        if self.action_residual_enabled and (not self.route_attention or self.route_cost_attention):
            raise ValueError('action residual requires four route inputs and no route-cost inputs')
        self.decoder_refinement = bool(self.config.get("decoder_refinement", False))
        self.decoder_refine_separable = bool(self.config.get("decoder_refine_separable", False))
        self.encoder_attention = bool(self.config.get("encoder_attention", False))
        self.encoder_attention_level = int(self.config.get("encoder_attention_level",3))
        if self.encoder_attention and self.encoder_attention_level not in (2,3):
            raise ValueError('encoder attention supports levels2(30x8) and3(15x4)')
        channels = tuple(self.config.get("channels", [24, 32, 48, 64, 96]))
        if len(channels) != 5 or any(c % 8 for c in channels):
            raise ValueError("channels must have five positive multiples of eight")
        c0, c1, c2, c3, c4 = channels
        width = int(self.config.get("width", 256))
        self.scal = nn.Sequential(nn.Linear(n_scalar, 192), nn.LayerNorm(192), nn.SiLU(),
                                  nn.Linear(192, 128), nn.SiLU())
        # 13 terrain + 6 ore + 3 hazard + 3 terrain costs + 2 ore properties
        # + 4 coordinates + rig indicator + heat deficit + visit count = 34.
        self.stem = nn.Sequential(nn.Conv2d(34, c0, 1, bias=False), _norm(c0), nn.SiLU())
        encoder_blocks = self.config.get("encoder_blocks", [0, 0, 1, 1])
        decoder_blocks = self.config.get("decoder_blocks", [0, 0, 0, 0])
        self.down = nn.ModuleList([Down(channels[i], channels[i + 1], encoder_blocks[i]) for i in range(4)])
        self.film = nn.ModuleList([nn.Linear(128, 2 * c) for c in channels])
        self.context = Residual(c4, dilation=2)
        self.up = nn.ModuleList([Up(channels[i + 1], channels[i], channels[i], decoder_blocks[i])
                                 for i in range(3, -1, -1)])
        if self.decoder_refinement:
            self.decoder_refine=nn.ModuleList([DecoderRefinement(channels[1],self.decoder_refine_separable),DecoderRefinement(channels[0],self.decoder_refine_separable)])
        self.crop = nn.Sequential(nn.Conv2d(c0 + 1, 48, 3, stride=2, padding=1), nn.SiLU(),
                                  nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.SiLU(),
                                  nn.Flatten(), nn.Linear(64 * 5 * 5, 128), nn.SiLU())
        self.attn_query = nn.Linear(128, 128)
        self.attn_key = nn.Conv2d(c4, 128, 1)
        self.attn_value = nn.Conv2d(c4, 128, 1)
        if self.use_prev_action:
            self.previous = nn.Embedding(n_actions + 1, 16)
        trunk_in = (c0 + 1) * 5 + 128 + 128 + 128 + (16 if self.use_prev_action else 0)
        if self.goal_attention:
            trunk_in += c0 + 2
        if self.route_attention:
            trunk_in += 4
        if self.route_cost_attention:
            trunk_in += 2
        self.trunk = nn.Sequential(nn.Linear(trunk_in, width), nn.LayerNorm(width), nn.SiLU(),
                                   nn.Linear(width, width), nn.SiLU())
        self.pi = nn.Linear(width, n_actions)
        self.v = nn.Linear(width, 1)
        self.goal = nn.Conv2d(c0, 1, 1)
        if self.route_attention:
            # Learned directional features at each destination. Labels may
            # come from a training planner; inference is only this CNN head.
            self.route = nn.Conv2d(c0, 4, 1)
        if self.route_cost_attention:
            self.route_cost = nn.Conv2d(c0, 2, 1)
        self.intent = nn.Linear(width, int(self.config.get("intent_classes", 8)))
        # Buffers contain coordinates/public constants, never map-specific data.
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        self.register_buffer("yy", yy.float()[None])
        self.register_buffer("xx", xx.float()[None])
        heat = torch.zeros(H, W)
        heat[70:74] = 1
        heat[74:78] = 2
        heat[78:82] = 3
        self.register_buffer("heat", heat[None])
        self.register_buffer("crop_offsets", torch.arange(-8, 9))
        self.register_buffer("neighbors", torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]]))
        # Nonpersistent public constants avoid constructing/copying a CPU
        # literal in each GPU call, including during optional graph capture.
        self.register_buffer('shield_levels',torch.arange(5,dtype=torch.float32),persistent=False)
        for layer in self.film:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.pi.weight, std=0.01)
        nn.init.zeros_(self.pi.bias)
        if self.encoder_attention:
            # Public coordinate/scalar features have already entered this
            # representation. No graph, location rule, or positional oracle.
            count=int(self.config.get('encoder_attention_blocks',2))
            if count<1:raise ValueError('encoder_attention_blocks must be positive')
            heads=int(self.config.get('encoder_attention_heads',4))
            expansion=int(self.config.get('encoder_attention_expansion',2))
            if heads<1 or expansion<1:raise ValueError('attention heads and expansion must be positive')
            self.encoder_transformer=nn.Sequential(*[
                EncoderAttentionBlock(channels[self.encoder_attention_level],heads,expansion) for _ in range(count)])
        if self.source_conditioned_route:
            source_width=int(self.config.get('source_route_width',64))
            if source_width<1:raise ValueError('source_route_width must be positive')
            self.route_context=SourceConditionedRoute(c0,source_width)
        if self.action_residual_enabled:
            if self.action_residual_kind=='mlp':
                residual_width=int(self.config.get('action_residual_width',64))
                if residual_width<1:raise ValueError('action residual width must be positive')
                residual_inputs=trunk_in if self.action_residual_use_route else trunk_in-4
                self.action_residual_head=nn.Sequential(nn.Linear(residual_inputs,residual_width),nn.SiLU(),
                                                         nn.Linear(residual_width,n_actions))
                nn.init.zeros_(self.action_residual_head[-1].weight)
                nn.init.zeros_(self.action_residual_head[-1].bias)
            else:
                self.action_residual_use_route=self.action_residual_kind=='gated_route'
                self.action_residual_head=GatedRouteResidual(width,n_actions,self.action_residual_use_route)

    def _features(self, mp, sc):
        b = len(sc)
        tc, oc = mp[:, 0].long(), mp[:, 1].long()
        hp, ht = mp[:, 2].float(), mp[:, 3].float()
        x = torch.round(sc[:, 0] * (W - 1)).long()
        y = torch.round(sc[:, 1] * (H - 1)).long()
        tab = sc[:, -TABLE_LEN:]
        terrain_tab = tab[:, :N_TCODE * 3].reshape(b, N_TCODE, 3)
        ore_tab = tab[:, N_TCODE * 3:].reshape(b, N_OCODE, 2)
        terrain_cost = terrain_tab.gather(1, tc.reshape(b, -1, 1).expand(-1, -1, 3))
        ore_props = ore_tab.gather(1, oc.reshape(b, -1, 1).expand(-1, -1, 2))
        shield = (sc[:, 40:45] * self.shield_levels).sum(1)
        visit = (mp[:, 4].float() if self.use_visits and mp.shape[1] > 4 else torch.zeros_like(hp))
        feature = torch.cat((
            F.one_hot(tc, N_TCODE).permute(0, 3, 1, 2).float(),
            F.one_hot(oc, N_OCODE)[..., 1:].permute(0, 3, 1, 2).float(),
            torch.stack(((ht > 0).float(), (hp > 0).float(), hp / ht.clamp_min(1)), 1),
            terrain_cost.transpose(1, 2).reshape(b, 3, H, W),
            ore_props.transpose(1, 2).reshape(b, 2, H, W),
            torch.stack((self.xx.expand(b, -1, -1) / (W - 1),
                         self.yy.expand(b, -1, -1) / (H - 1),
                         (self.xx - x[:, None, None]) / (W - 1),
                         (self.yy - y[:, None, None]) / (H - 1),
                         ((self.xx == x[:, None, None]) & (self.yy == y[:, None, None])).float(),
                         (self.heat - shield[:, None, None]).clamp_min(0) / 3,
                         torch.log1p(visit) / math.log(32)), 1),
        ), 1)
        return feature, x, y

    @staticmethod
    def _condition(x, conditioning):
        scale, shift = conditioning.chunk(2, dim=1)
        return x * (1 + scale[:, :, None, None]) + shift[:, :, None, None]

    def _route_logits(self,z,crop_feature,global_feature):
        logits=self.route(z)
        if self.source_conditioned_route:
            logits=logits+self.route_context(z,crop_feature,global_feature)
        return logits

    def _encode(self, mp, sc, prev_action=None, return_route=False, return_inputs=False):
        b = len(sc)
        feature, x, y = self._features(mp, sc)
        scalar = self.scal(sc)
        z = self._condition(self.stem(feature), self.film[0](scalar))
        skips = [z]
        for i, layer in enumerate(self.down):
            z = self._condition(layer(z), self.film[i + 1](scalar))
            if self.encoder_attention and i+1==self.encoder_attention_level:
                z=self.encoder_transformer(z)
            skips.append(z)
        z = self.context(z)
        key = self.attn_key(z).reshape(b, 4, 32, -1)
        value = self.attn_value(z).reshape(b, 4, 32, -1)
        query = self.attn_query(scalar).reshape(b, 4, 32, 1)
        weights = ((key * query).sum(2) / math.sqrt(32)).softmax(-1)
        global_feature = (value * weights[:, :, None]).sum(-1).reshape(b, 128)
        for index,(layer, skip) in enumerate(zip(self.up, reversed(skips[:-1]))):
            z = layer(z, skip)
            if self.decoder_refinement and index>=len(self.up)-2:
                z=self.decoder_refine[index-(len(self.up)-2)](z)

        # Gather fixed observation-relative windows; no action or route selection.
        padded = F.pad(z, (8, 8, 8, 8))
        valid = F.pad(z.new_ones((b, 1, H, W)), (8, 8, 8, 8))
        padded = torch.cat((padded, valid), 1).flatten(2)
        py = y[:, None, None] + self.crop_offsets[None, :, None] + 8
        px = x[:, None, None] + self.crop_offsets[None, None, :] + 8
        crop_idx = (py * (W + 16) + px).reshape(b, 1, -1)
        crop = padded.gather(2, crop_idx.expand(-1, padded.shape[1], -1))
        crop_feature = self.crop(crop.reshape(b, -1, 17, 17))
        ny = y[:, None] + self.neighbors[None, :, 0] + 8
        nx = x[:, None] + self.neighbors[None, :, 1] + 8
        ni = (ny * (W + 16) + nx)[:, None]
        local = padded.gather(2, ni.expand(-1, padded.shape[1], -1)).flatten(1)
        parts = [local, crop_feature, global_feature, scalar]
        if self.use_prev_action:
            if prev_action is None:
                prev_action = torch.full((b,), -1, dtype=torch.long, device=sc.device)
            parts.append(self.previous(prev_action.long() + 1))
        if self.goal_attention:
            # Learned attention, rather than a discrete target/controller. The
            # auxiliary goal head and actor can now train each other directly.
            goal_weights = self.goal(z).flatten(1).softmax(-1)
            goal_feature = (z.flatten(2) * goal_weights[:, None]).sum(-1)
            goal_x = (goal_weights * self.xx.flatten(1)).sum(1) / (W - 1)
            goal_y = (goal_weights * self.yy.flatten(1)).sum(1) / (H - 1)
            relative_goal = torch.stack((goal_x - sc[:, 0], goal_y - sc[:, 1]), 1)
            parts.extend((goal_feature, relative_goal))
        route_logits=None
        if self.route_attention:
            if not self.goal_attention:
                goal_weights = self.goal(z).flatten(1).softmax(-1)
            if self.source_conditioned_route or return_route:
                route_logits=self._route_logits(z,crop_feature,global_feature)
                direction_features=route_logits.softmax(1).flatten(2)
            else:
                # Retain the original disabled-feature graph and lifetimes.
                direction_features=self.route(z).softmax(1).flatten(2)
            parts.append((direction_features * goal_weights[:, None]).sum(-1))
        if self.route_cost_attention:
            if not (self.goal_attention or self.route_attention):
                goal_weights = self.goal(z).flatten(1).softmax(-1)
            # Positive learned predictions, softly pooled under the learned
            # destination distribution. No budget threshold or route search.
            cost_features = F.softplus(self.route_cost(z)).flatten(2)
            parts.append((cost_features * goal_weights[:, None]).sum(-1))
        if return_inputs:
            inputs=torch.cat(parts,1)
            h=self.trunk(inputs)
            return (h,z,route_logits,inputs) if return_route else (h,z,inputs)
        h = self.trunk(torch.cat(parts, 1))
        return (h,z,route_logits) if return_route else (h,z)

    def residual_logits(self,inputs,hidden=None):
        if self.action_residual_kind=='mlp':
            return self.action_residual_head(inputs if self.action_residual_use_route else inputs[:,:-4])
        if hidden is None:hidden=self.trunk(inputs)
        return self.action_residual_head(inputs,hidden)

    def forward(self, mp, sc, mask=None, prev_action=None):
        if self.action_residual_enabled:
            h,_,inputs=self._encode(mp,sc,prev_action,return_inputs=True)
            logits=self.pi(h)+self.residual_logits(inputs,h)
        else:
            h, _ = self._encode(mp, sc, prev_action)
            logits = self.pi(h)
        if mask is not None:
            logits = self.masked(logits, mask)
        return logits, self.v(h).squeeze(-1)

    def forward_aux(self, mp, sc, mask=None, prev_action=None):
        if self.action_residual_enabled:
            h,z,inputs=self._encode(mp,sc,prev_action,return_inputs=True)
            logits=self.pi(h)+self.residual_logits(inputs,h)
        else:
            h, z = self._encode(mp, sc, prev_action)
            logits = self.pi(h)
        if mask is not None:
            logits = self.masked(logits, mask)
        return logits, self.v(h).squeeze(-1), self.goal(z).flatten(1), self.intent(h)

    def forward_routes(self, mp, sc, mask=None, prev_action=None):
        if not self.route_attention:
            raise ValueError('forward_routes requires route_attention=True')
        if self.action_residual_enabled:
            h,z,route_logits,inputs=self._encode(mp,sc,prev_action,return_route=True,return_inputs=True)
            logits=self.pi(h)+self.residual_logits(inputs,h)
        else:
            if self.source_conditioned_route:h,z,route_logits=self._encode(mp,sc,prev_action,return_route=True)
            else:h,z=self._encode(mp,sc,prev_action)
            logits = self.pi(h)
        if mask is not None:
            logits = self.masked(logits, mask)
        return logits, self.v(h).squeeze(-1), self.goal(z).flatten(1), self.intent(h), (route_logits if self.source_conditioned_route or self.action_residual_enabled else self.route(z))

    def forward_costs(self, mp, sc, mask=None, prev_action=None):
        """Aux outputs, optional direction logits, and positive fuel/tick maps.

        The final tensor has shape (B,2,120,32). Its two learned channels are
        supervised in training in checkpoint-configured units (historically
        fuel/1100 and ticks/3000); inference applies
        no distance calculation or resource rule to these predictions.
        """
        if not self.route_cost_attention:
            raise ValueError('forward_costs requires route_cost_attention=True')
        if self.source_conditioned_route:h,z,route_logits=self._encode(mp,sc,prev_action,return_route=True)
        else:h,z=self._encode(mp,sc,prev_action)
        logits = self.pi(h)
        if mask is not None:
            logits = self.masked(logits, mask)
        routes = route_logits if self.source_conditioned_route else (self.route(z) if self.route_attention else None)
        return logits, self.v(h).squeeze(-1), self.goal(z).flatten(1), self.intent(h), routes, F.softplus(self.route_cost(z))

    @staticmethod
    def masked(logits, mask):
        # finfo-safe for float16 inference, including all-false terminal masks.
        return logits.masked_fill(~mask.bool(), torch.finfo(logits.dtype).min)


def convert_goal_checkpoint(source, target):
    """Enable goal attention while preserving an existing spatial policy.

    Only the actor trunk's first weight matrix gains columns. They are zero,
    so the existing policy is initially unchanged; gradients can learn their
    contribution. Optimizer state is dropped because that matrix changes shape.
    """
    from pathlib import Path
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    config = dict(checkpoint["config"])
    if config.get("architecture") != "spatial":
        raise ValueError("convert_goal_checkpoint expects a spatial checkpoint")
    network = dict(config.get("network", {}))
    if network.get("goal_attention", False):
        raise ValueError("checkpoint already has goal attention")
    network["goal_attention"] = True
    config.update(network=network, goal_attention_converted_from=str(source))
    state = dict(checkpoint["model"])
    extra = state["goal.weight"].shape[1] + 2
    weight = state["trunk.0.weight"]
    # Goal features precede optional route and cost features in _encode.
    suffix = 4 * bool(network.get('route_attention', False)) + 2 * bool(network.get('route_cost_attention', False))
    insertion = weight.shape[1] - suffix
    state["trunk.0.weight"] = torch.cat((weight[:, :insertion], weight.new_zeros((weight.shape[0], extra)), weight[:, insertion:]), 1)
    result = {key: value for key, value in checkpoint.items() if key not in ("model", "optim", "config")}
    result.update(model=state, config=config)
    model = Network(config["n_scalar"], config.get("n_actions", 44), network)
    model.load_state_dict(state)
    destination = Path(target)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(result, temporary)
    temporary.replace(destination)
    return result


def convert_route_checkpoint(source, target):
    """Append four learned route-attention inputs without changing old weights."""
    from pathlib import Path
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    config = dict(checkpoint['config'])
    if config.get('architecture') != 'spatial':
        raise ValueError('convert_route_checkpoint expects a spatial checkpoint')
    network = dict(config.get('network', {}))
    if network.get('route_attention', False):
        raise ValueError('checkpoint already has route attention')
    network['route_attention'] = True
    config.update(network=network, route_attention_converted_from=str(source))
    model = Network(config['n_scalar'], config.get('n_actions',44), network)
    state = dict(checkpoint['model'])
    weight = state['trunk.0.weight']
    insertion = weight.shape[1] - 2 * bool(network.get('route_cost_attention', False))
    state['trunk.0.weight'] = torch.cat((weight[:, :insertion], weight.new_zeros((len(weight),4)), weight[:, insertion:]),1)
    state['route.weight'] = model.route.weight.detach().clone()
    state['route.bias'] = model.route.bias.detach().clone()
    model.load_state_dict(state)
    result = {k: v for k,v in checkpoint.items() if k not in ('model','optim','config')}
    result.update(model=state,config=config)
    destination=Path(target);destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_suffix(destination.suffix+'.tmp')
    torch.save(result,temporary);temporary.replace(destination)
    return result


def convert_cost_checkpoint(source, target):
    """Append two cost-attention inputs with zero actor columns and new heads."""
    from pathlib import Path
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    config = dict(checkpoint['config'])
    if config.get('architecture') != 'spatial':
        raise ValueError('convert_cost_checkpoint expects a spatial checkpoint')
    network = dict(config.get('network', {}))
    if network.get('route_cost_attention', False):
        raise ValueError('checkpoint already has route cost attention')
    network['route_cost_attention'] = True
    config.update(network=network, route_cost_converted_from=str(source))
    config.pop('network_file', None)
    model = Network(config['n_scalar'], config.get('n_actions',44), network)
    state = dict(checkpoint['model'])
    weight = state['trunk.0.weight']
    state['trunk.0.weight'] = torch.cat((weight, weight.new_zeros((len(weight),2))),1)
    state['route_cost.weight'] = model.route_cost.weight.detach().clone()
    state['route_cost.bias'] = model.route_cost.bias.detach().clone()
    model.load_state_dict(state)
    result = {k:v for k,v in checkpoint.items() if k not in ('model','optim','config','critic','critic_optim','reference')}
    result.update(model=state,config=config)
    destination=Path(target);destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_suffix(destination.suffix+'.tmp')
    torch.save(result,temporary);temporary.replace(destination)
    return result


def convert_refinement_checkpoint(source,target,separable=False):
    """Add two zero-final-convolution decoder residual blocks, preserving policy."""
    from pathlib import Path
    checkpoint=torch.load(source,map_location='cpu',weights_only=False)
    config=dict(checkpoint['config'])
    if config.get('architecture')!='spatial':raise ValueError('refinement conversion expects a spatial checkpoint')
    network=dict(config.get('network',{}))
    if network.get('decoder_refinement',False):raise ValueError('checkpoint already has decoder refinement')
    network['decoder_refinement']=True
    network['decoder_refine_separable']=bool(separable)
    config.update(network=network,decoder_refinement_converted_from=str(source));config.pop('network_file',None)
    model=Network(config['n_scalar'],config.get('n_actions',44),network)
    state=dict(checkpoint['model'])
    for name,value in model.state_dict().items():
        if name.startswith('decoder_refine.'):state[name]=value.detach().clone()
    model.load_state_dict(state)
    result={key:value for key,value in checkpoint.items() if key not in ('model','optim','config','critic','critic_optim','reference')}
    result.update(model=state,config=config)
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_suffix(target.suffix+'.tmp');torch.save(result,temp);temp.replace(target)
    return result


def convert_encoder_attention_checkpoint(source,target,level=3,blocks=2,heads=4,expansion=2):
    """Append identity transformer blocks while retaining every source tensor."""
    from pathlib import Path
    checkpoint=torch.load(source,map_location='cpu',weights_only=False)
    config=dict(checkpoint['config'])
    if config.get('architecture')!='spatial':raise ValueError('encoder attention conversion expects a spatial checkpoint')
    network=dict(config.get('network',{}))
    if network.get('encoder_attention',False):raise ValueError('checkpoint already has encoder attention')
    network.update(encoder_attention=True,encoder_attention_level=int(level),encoder_attention_blocks=int(blocks),
                   encoder_attention_heads=int(heads),encoder_attention_expansion=int(expansion))
    config.update(network=network,encoder_attention_converted_from=str(source));config.pop('network_file',None)
    model=Network(config['n_scalar'],config.get('n_actions',44),network)
    state=dict(checkpoint['model'])
    for name,value in model.state_dict().items():
        if name.startswith('encoder_transformer.'):state[name]=value.detach().clone()
    model.load_state_dict(state)
    result={key:value for key,value in checkpoint.items() if key not in ('model','optim','config','critic','critic_optim','reference')}
    result.update(model=state,config=config)
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_suffix(target.suffix+'.tmp');torch.save(result,temp);temp.replace(target)
    return result


def convert_source_route_checkpoint(source,target,width=64):
    """Add a zero residual route head conditioned on existing public features."""
    from pathlib import Path
    checkpoint=torch.load(source,map_location='cpu',weights_only=False)
    config=dict(checkpoint['config']);network=dict(config.get('network',{}))
    if config.get('architecture')!='spatial' or not network.get('route_attention',False):
        raise ValueError('source-route conversion expects a spatial route-attention checkpoint')
    if network.get('source_conditioned_route',False):raise ValueError('source route conditioning is already enabled')
    network.update(source_conditioned_route=True,source_route_width=int(width))
    config.update(network=network,source_route_converted_from=str(source));config.pop('network_file',None)
    model=Network(config['n_scalar'],config.get('n_actions',44),network)
    state=dict(checkpoint['model'])
    for name,value in model.state_dict().items():
        if name.startswith('route_context.'):state[name]=value.detach().clone()
    model.load_state_dict(state)
    result={key:value for key,value in checkpoint.items() if key not in ('model','optim','config','critic','critic_optim','reference')}
    result.update(model=state,config=config)
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix(target.suffix+'.tmp');torch.save(result,temporary);temporary.replace(target)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Enable learned soft goal attention in a spatial checkpoint")
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--enable", choices=['goal','route','cost','refine','encoder_attention','source_route'], default='goal')
    parser.add_argument("--refine-kind", choices=['full','separable'], default='full')
    parser.add_argument("--attention-level",type=int,choices=[2,3],default=3)
    parser.add_argument("--source-route-width",type=int,default=64)
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    convert = {'goal':convert_goal_checkpoint,'route':convert_route_checkpoint,'cost':convert_cost_checkpoint,
               'refine':convert_refinement_checkpoint,'encoder_attention':convert_encoder_attention_checkpoint,
               'source_route':convert_source_route_checkpoint}[arguments.enable]
    extra={'separable':arguments.refine_kind=='separable'} if arguments.enable=='refine' else ({'level':arguments.attention_level} if arguments.enable=='encoder_attention' else {})
    if arguments.enable=='source_route':extra={'width':arguments.source_route_width}
    converted = convert(arguments.source,arguments.out,**extra)
    print({"source": arguments.source, "out": arguments.out,
           "goal_attention": converted["config"]["network"].get("goal_attention",False),
           "route_attention": converted["config"]["network"].get("route_attention",False),
           "route_cost_attention": converted["config"]["network"].get("route_cost_attention",False),
           "decoder_refinement": converted["config"]["network"].get("decoder_refinement",False),
           "decoder_refine_separable": converted["config"]["network"].get("decoder_refine_separable",False),
           "encoder_attention": converted["config"]["network"].get("encoder_attention",False),
           "source_conditioned_route": converted["config"]["network"].get("source_conditioned_route",False),
           "trunk_shape": tuple(converted["model"]["trunk.0.weight"].shape)})

