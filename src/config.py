from dataclasses import asdict, dataclass


@dataclass
class FeatureConfig:
    lags: int = 10
    sma_short: int = 5
    sma_long: int = 20
    ema_span: int = 10
    volatility_window: int = 10

    def validate(self) -> None:
        if self.lags < 1:
            raise ValueError("lags must be >= 1")
        if self.sma_short < 2 or self.sma_long < 2:
            raise ValueError("sma windows must be >= 2")
        if self.sma_short >= self.sma_long:
            raise ValueError("sma_short must be smaller than sma_long")
        if self.ema_span < 2:
            raise ValueError("ema_span must be >= 2")
        if self.volatility_window < 2:
            raise ValueError("volatility_window must be >= 2")

    @property
    def min_history(self) -> int:
        return max(
            self.lags + 1,
            self.sma_long,
            self.ema_span + 1,
            self.volatility_window + 1,
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainingConfig:
    test_size: float = 0.2
    random_state: int = 42

    def validate(self) -> None:
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must be between 0 and 1")

