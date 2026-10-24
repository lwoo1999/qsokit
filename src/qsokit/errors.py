"""Package-wide errors. Catch these, not bare Exception."""


class QsoKitError(Exception):
    """Base error for this package."""


class AlignmentError(QsoKitError):
    """Two ID sequences were expected to be in the same order and were not."""


class ContractError(QsoKitError):
    """A table or array violated a structural invariant."""
