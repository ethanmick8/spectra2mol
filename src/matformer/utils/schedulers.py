from torch.optim.lr_scheduler import LambdaLR


class NoamLR(LambdaLR):
    """Noam schedule from Vaswani et al. 2017 ('Attention is All You Need').

    lr = factor × d_model^(−0.5) × min(step^(−0.5), step × warmup_steps^(−1.5))

    Paired Adam settings (Wu et al. / original paper):
        lr=1.0, betas=(0.9, 0.98), eps=1e-9

    With d_model=512, warmup_steps=3000, factor=1 the effective peak LR ≈ 8e-4
    (at the warmup crossover), then decays as 1/√step indefinitely.

    Unlike OneCycleLR this schedule does not require knowing total_steps upfront
    and has no hard floor — it is appropriate when training length varies.
    """

    def __init__(self, optimizer, d_model: int, warmup_steps: int, factor: float = 1.0):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.factor = factor
        super().__init__(optimizer, lr_lambda=self._rate)

    def _rate(self, step: int) -> float:
        if step == 0:
            step = 1
        return self.factor * (
            self.d_model ** (-0.5)
            * min(step ** (-0.5), step * self.warmup_steps ** (-1.5))
        )
