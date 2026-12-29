from time import perf_counter


class ScalarWriter:
    """Track training progress independently of validation and wall-clock pauses."""

    def __init__(self):
        self.step = 0
        self.tokens_seen = None
        self.mode = ""
        self.timer = perf_counter()

    def set_step(self, step, mode="train", tokens_seen=None):
        now = perf_counter()
        elapsed = now - self.timer
        previous_step, previous_tokens = self.step, self.tokens_seen
        training = self.mode == mode == "train"
        self.mode, self.step, self.tokens_seen = mode, step, tokens_seen
        self.timer = now
        if training and step > previous_step and elapsed > 0:
            speeds = {"steps_per_sec": (step - previous_step) / elapsed}
            if tokens_seen is not None and previous_tokens is not None:
                speeds["tokens_per_sec"] = (tokens_seen - previous_tokens) / elapsed
            self.add_scalars(speeds)

    def _object_name(self, object_name):
        return f"{object_name}_{self.mode}"

    def add_scalar(self, scalar_name, scalar):
        self.add_scalars({scalar_name: scalar})

    def add_scalars(self, scalars):
        values = {self._object_name(k): v for k, v in scalars.items()}
        by_tokens = {}
        if self.tokens_seen is not None:
            by_tokens = {f"by_tokens/{k}": v for k, v in values.items()}
            values["tokens_seen"] = self.tokens_seen
        self._write_scalars(values, by_tokens)

    def _write_scalars(self, values, by_tokens):
        raise NotImplementedError
