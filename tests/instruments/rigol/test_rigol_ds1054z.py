#
# This file is part of the PyMeasure package.
#
# Copyright (c) 2013-2026 PyMeasure Developers
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#

import warnings

import numpy as np

from pymeasure.test import expected_protocol
from pymeasure.instruments.rigol import DS1054Z


def test_download_data_stops_acquisition_first():
    """download_data() must :STOP the scope before touching :WAVeform settings,
    otherwise the DS1054Z silently ignores the requested point count."""
    # Deliberately pick a byte count whose TMC header length is NOT 10 characters
    # (i.e. not "#8" + 8 digits), to also catch a hardcoded `raw[10:]` header strip.
    data_str = "1.0,2.0,3.0"  # 11 bytes -> header is "#2" + "11" = 4 chars, not 10
    header = f"#{len(str(len(data_str)))}{len(data_str)}"
    assert header == "#211"

    with expected_protocol(
        DS1054Z,
        [
            (b":STOP", None),
            (b":WAVeform:SOURce CHAN2", None),
            (b":WAVeform:MODE NORM", None),
            (b":WAVeform:POINts 1000", None),
            (b":WAVeform:PREamble?",
             b"2,0,3,1,1.000000e-06,-1.500000e-06,0,4.000000e-02,0,127"),
            (b":WAVeform:FORMat ASC", None),
            (b":WAVeform:DATA?", (header + data_str).encode()),
        ],
    ) as inst:
        data, preamble = inst.download_data(source="channel2", points=1000)

    np.testing.assert_array_equal(data, np.array([1.0, 2.0, 3.0]))
    assert preamble["points"] == 3
    assert preamble["format"] == "ASCII"
    assert preamble["type"] == "NORMAL"


def test_waveform_data_parses_header_of_arbitrary_digit_length():
    """The TMC block header digit-count field must be read dynamically, not
    assumed to always total 10 characters (`#` + 1 digit + 8-digit count)."""
    # range starts at 10 (not 0) so a corrupted header strip changes the first
    # value's magnitude instead of coincidentally re-parsing to the same 0.0.
    data_str = ",".join(f"{i / 10:.6e}" for i in range(10, 35))
    n_digits = len(str(len(data_str)))
    header = f"#{n_digits}{len(data_str)}"
    assert header != "#8" + str(len(data_str)).zfill(8), (
        "header must not accidentally match the old hardcoded 10-char strip")

    with expected_protocol(
        DS1054Z,
        [
            (b":WAVeform:FORMat ASC", None),
            (b":WAVeform:DATA?", (header + data_str).encode()),
        ],
    ) as inst:
        values = inst.waveform_data

    expected = [i / 10 for i in range(10, 35)]
    assert values == expected


def test_current_configuration_no_future_warning():
    """bwlimit/coupling map non-numeric SCPI strings ("OFF"/"20M", "AC"/"DC"/"GND"),
    so they need cast=str -- otherwise Instrument.control's default cast=float fails
    on every read and raises FutureWarning (soon a hard error)."""
    with expected_protocol(
        DS1054Z,
        [
            (b":CHANnel3:BWLimit?", b"OFF"),
            (b":CHANnel3:COUPling?", b"DC"),
            (b":CHANnel3:DISPlay?", b"1"),
            (b":CHANnel3:INVert?", b"0"),
            (b":CHANnel3:OFFSet?", b"-1.5"),
            (b":CHANnel3:PROBe?", b"10.0"),
            (b":CHANnel3:RANGe?", b"6.0"),
            (b":CHANnel3:SCALe?", b"0.75"),
        ],
    ) as inst:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            config = inst.ch3.current_configuration

    assert config == {
        "CHAN": 3, "BWL": "OFF", "COUP": "DC", "DISP": True, "INV": False,
        "OFFS": -1.5, "PROB": 10.0, "RANG": 6.0, "SCAL": 0.75, "IMP": "1MOhm",
    }


def test_label_strips_quotes():
    """label's getter previously returned the raw quoted SCPI string (e.g. '"CH1"')
    instead of the stripped label, because get_process_list is only invoked for
    multi-token responses -- a single quoted label takes the get_process branch."""
    with expected_protocol(
        DS1054Z,
        [(b":CHANnel1:LABel?", b'"CH1"')],
    ) as inst:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            label = inst.ch1.label

    assert label == "CH1"
