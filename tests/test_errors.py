from qsokit.errors import AlignmentError, ContractError, QsoKitError


def test_contract_and_alignment_keep_their_names():
    assert issubclass(ContractError, QsoKitError)
    assert issubclass(AlignmentError, QsoKitError)
    assert ContractError.__name__ == "ContractError"
    assert AlignmentError.__name__ == "AlignmentError"
    assert QsoKitError.__name__ == "QsoKitError"


def test_errors_carry_the_message():
    assert str(ContractError("null source_id")) == "null source_id"
    assert AlignmentError("ids not aligned").args == ("ids not aligned",)
