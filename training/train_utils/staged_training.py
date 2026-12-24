from dataclasses import dataclass
import math


LAYOUT_PARAMETER_PREFIXES = (
    "instance_latent_decoder.layout_query_tokens",
    "instance_latent_decoder.proj_",
    "instance_latent_decoder.layout_decoder.",
    "instance_latent_decoder.layout_head.",
)


def is_layout_parameter(name):
    return name.removeprefix("module.").startswith(LAYOUT_PARAMETER_PREFIXES)


@dataclass(frozen=True)
class LayoutTrainingStage:
    classification_steps: int
    total_steps: int

    @classmethod
    def from_config(cls, config, total_steps):
        if not config or not config.get("enabled", False):
            return None
        if config.get("allow_zero_layout_loss") is not True:
            raise ValueError("Staged training requires the explicit zero-layout-loss exception")
        steps = int(config["classification_steps"])
        if total_steps is None or not 0 < steps < int(total_steps):
            raise ValueError("Require 0 < classification_steps < max_train_steps")
        return cls(steps, int(total_steps))

    def layout_enabled(self, completed_steps):
        return int(completed_steps) >= self.classification_steps

    def checkpoint_state(self):
        return dict(classification_steps=self.classification_steps, total_steps=self.total_steps)


class StagedLearningRate:
    def __init__(self, *, role, total_steps, classification_steps, peak_lr,
                 joint_peak_lr=None, warmup_steps=3600, layout_warmup_steps=1000,
                 min_lr=2e-7, classification_end_fraction=0.5):
        self.role = str(role)
        self.total_steps = int(total_steps)
        self.classification_steps = int(classification_steps)
        self.peak_lr = float(peak_lr)
        self.joint_peak_lr = None if joint_peak_lr is None else float(joint_peak_lr)
        self.warmup_steps = int(warmup_steps)
        self.layout_warmup_steps = int(layout_warmup_steps)
        self.min_lr = float(min_lr)
        self.classification_end_fraction = float(classification_end_fraction)
        if self.role not in ("classification", "layout"):
            raise ValueError(f"Unknown staged LR role: {self.role}")
        if not 0 < self.classification_steps < self.total_steps:
            raise ValueError("Invalid staged LR boundary")
        if not (0 <= self.min_lr < self.peak_lr and math.isfinite(self.peak_lr)):
            raise ValueError("Require finite peak_lr > min_lr >= 0")
        if self.role == "layout":
            if not 0 < self.layout_warmup_steps < self.total_steps - self.classification_steps:
                raise ValueError("Layout warmup must fit inside the joint phase")
        else:
            if not 0 < self.warmup_steps < self.classification_steps:
                raise ValueError("Classification warmup must fit inside the first phase")
            if not 0 < self.classification_end_fraction <= 1:
                raise ValueError("Invalid classification_end_fraction")
            if not self.min_lr < self.joint_peak_lr < self.peak_lr * self.classification_end_fraction:
                raise ValueError("Joint classification LR must decrease at the boundary")

    @staticmethod
    def _cosine(start, end, fraction):
        return end + (start - end) * (1 + math.cos(math.pi * fraction)) / 2

    def __call__(self, where):
        if not math.isfinite(float(where)) or not 0 <= float(where) <= 1 + 1e-8:
            raise ValueError(f"Invalid optimizer-step progress: {where}")
        step = min(round(float(where) * self.total_steps), self.total_steps)
        boundary = self.classification_steps
        if self.role == "layout":
            if step < boundary:
                return 0.0
            warmup_end = boundary + self.layout_warmup_steps
            if step < warmup_end:
                return self.min_lr + (self.peak_lr - self.min_lr) * (step - boundary) / self.layout_warmup_steps
            return self._cosine(self.peak_lr, self.min_lr,
                                (step - warmup_end) / (self.total_steps - warmup_end))
        if step < self.warmup_steps:
            return self.min_lr + (self.peak_lr - self.min_lr) * step / self.warmup_steps
        if step < boundary:
            return self._cosine(self.peak_lr, self.peak_lr * self.classification_end_fraction,
                                (step - self.warmup_steps) / (boundary - self.warmup_steps))
        return self._cosine(self.joint_peak_lr, self.min_lr,
                            (step - boundary) / (self.total_steps - boundary))


def validate_staged_optimizer(model, optimizers, stage):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    layout_names = {name for name in names.values() if is_layout_parameter(name)}
    if not layout_names:
        raise ValueError("Staged training found no layout-specific parameters")
    for wrapper in optimizers:
        for group, schedules in zip(wrapper.optimizer.param_groups, wrapper.schedulers):
            schedule = schedules.get("lr")
            if not isinstance(schedule, StagedLearningRate):
                raise ValueError("Every staged optimizer group needs a StagedLearningRate")
            if (schedule.total_steps, schedule.classification_steps) != (stage.total_steps, stage.classification_steps):
                raise ValueError("LR schedule and training-stage boundaries disagree")
            expected_layout = schedule.role == "layout"
            for parameter in group["params"]:
                if is_layout_parameter(names[id(parameter)]) != expected_layout:
                    raise ValueError(f"Wrong staged LR group for {names[id(parameter)]}")
                if expected_layout and not parameter.requires_grad:
                    raise ValueError("Layout must be registered as trainable before DDP construction")
