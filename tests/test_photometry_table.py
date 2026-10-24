import numpy as np
import pandas as pd
import pytest

from qsokit.errors import ContractError
from qsokit.sed.photometry_table import validate_photometry


def row(**kwargs):
    return {
        "source_id": "ext:test",
        "band": "wise_w3",
        "fnu_jy": -2e-4,
        "sigma_stat_jy": 1e-4,
        "kind": "gaussian",
        "cal_version": "user-v1",
        "source": "own-photometry",
        **kwargs,
    }


def test_signed_flux_provenance_optional_columns_and_input_are_preserved():
    original = pd.DataFrame([row(source_id="desi:00017", note="keep")], index=[8])
    saved = original.copy(deep=True)
    result = validate_photometry(original)
    pd.testing.assert_frame_equal(original, saved)
    assert result.source_id.tolist() == ["desi:17"]
    assert result.fnu_jy.tolist() == [-2e-4]
    assert result.kind.tolist() == ["gaussian"]
    assert result.note.tolist() == ["keep"]
    assert result.cal_version.tolist() == ["user-v1"]
    assert result.source.tolist() == ["own-photometry"]
    assert result.limit_nsigma.isna().all()
    assert result.cal_frac.isna().all()
    assert result.index.tolist() == [8]


def test_upper_limit_and_blend_are_distinct_without_replacing_measurement():
    frame = pd.DataFrame(
        [
            row(kind="upper_limit", limit_nsigma=3),
            row(source_id="ext:blend", kind="blend_upper", limit_nsigma=np.nan),
        ]
    )
    result = validate_photometry(frame)
    assert result.fnu_jy.tolist() == [-2e-4, -2e-4]
    assert result.kind.tolist() == ["upper_limit", "blend_upper"]
    assert result.limit_nsigma.iloc[0] == 3
    assert pd.isna(result.limit_nsigma.iloc[1])


@pytest.mark.parametrize(
    "updates,match",
    [
        ({"band": "2mass_j"}, "band.*no-NIR"),
        ({"band": None}, "band.*no-NIR"),
        ({"kind": "detection"}, "unsupported kind"),
        ({"kind": "upper_limit"}, "upper_limit needs limit_nsigma"),
        ({"kind": "upper_limit", "limit_nsigma": 0}, "upper_limit needs limit_nsigma"),
        (
            {"kind": "upper_limit", "limit_nsigma": np.inf},
            "upper_limit needs limit_nsigma",
        ),
        ({"kind": "gaussian", "limit_nsigma": 3}, "only applies to upper_limit"),
        ({"kind": "blend_upper", "limit_nsigma": 3}, "only applies to upper_limit"),
        ({"sigma_stat_jy": 0}, "sigma_stat"),
        ({"sigma_stat_jy": np.inf}, "sigma_stat"),
        ({"fnu_jy": np.nan}, "fnu_jy"),
        ({"fnu_jy": "bad"}, "could not convert"),
        ({"cal_frac": -0.01}, "cal_frac"),
        ({"cal_frac": np.inf}, "cal_frac"),
        ({"source_id": "ext:bad name"}, "source_id"),
        ({"cal_version": ""}, "cal_version"),
        ({"source": None}, "source.*provenance"),
    ],
)
def test_invalid_records_report_row_identity_and_reason(updates, match):
    with pytest.raises(ContractError, match=match) as error:
        validate_photometry(pd.DataFrame([row(**updates)]))
    assert "photometry row 0" in str(error.value)
    assert "source_id=" in str(error.value)


def test_missing_columns_and_duplicate_measurements_are_explicit_errors():
    with pytest.raises(ContractError, match="missing required columns.*kind"):
        validate_photometry(pd.DataFrame([row()]).drop(columns="kind"))
    with pytest.raises(ContractError, match="duplicate source_id/band"):
        validate_photometry(
            pd.DataFrame([row(source_id="desi:0001"), row(source_id="desi:1")])
        )
    frame = pd.DataFrame([row()])
    with pytest.raises(ContractError, match="duplicate column"):
        validate_photometry(pd.concat([frame, frame[["band"]]], axis=1))
