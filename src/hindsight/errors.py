class ContractError(ValueError):
    """Input data or policy violates the documented contract. Safe to show to users."""


class InsufficientUnits(ContractError):
    """A sample has too few occupied buckets for inference."""
