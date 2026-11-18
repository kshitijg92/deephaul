"""Native exploratory tool surface. The trusted parent keeps the bound episode ID."""
from .step_loop import checked_rpc

ACTION_TOOLS = ("move_to", "return_to_base", "moves", "scan", "sell", "buy", "use",
                "jettison", "end_run", "switch_bit")


class NativeTools:
    def __init__(self, *, rpc, start):
        if start["agent"]["kind"] != "native":
            raise ValueError("native agent required")
        opened = checked_rpc(rpc, "episode.start", start)
        self._episode = opened["episode_id"]
        self._rpc = rpc
        self.observation = opened["observation"]
        self._i = self.observation["status"]["calls_used"] + 1
        self._pending = None

    def call(self, name, arguments):
        if name not in ACTION_TOOLS or not isinstance(arguments, dict) or "type" in arguments:
            raise ValueError("unknown action tool or invalid arguments")
        action = dict(arguments, type=name)
        if self._pending is not None and self._pending != action:
            raise ValueError("previous action awaits acknowledgement")
        self._pending = action
        result = checked_rpc(self._rpc, "play.act", dict(episode_id=self._episode, i=self._i, action=action))
        self.observation = result["observation"]
        self._i = self.observation["status"]["calls_used"] + 1
        self._pending = None
        return result
