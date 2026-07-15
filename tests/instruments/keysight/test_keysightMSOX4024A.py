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

from pymeasure.test import expected_protocol
from pymeasure.instruments.keysight import KeysightMSOX4024A


def test_waveform_data_no_future_warning_and_parses_header():
    """waveform_data() must not route the response through values()'s auto-float-cast
    (which chokes on the header glued to the first sample and raises FutureWarning),
    and must strip the IEEE-488.2 block header dynamically rather than a hardcoded
    10-char slice."""
    # Reproduces the real device response reported in the FutureWarning:
    # "#800013957 5.71705e-002" is header "#8" + 8-digit byte count "00013957"
    # immediately followed (no comma) by the first sample.
    data_str = "5.71705e-002,1.234560e-01,-6.789010e-02"
    header = "#800013957"  # 10-char header, deliberately not matching len(data_str)
    raw_response = (header + data_str).encode()

    with expected_protocol(
        KeysightMSOX4024A,
        [
            (b":waveform:format ASC", None),
            (b":waveform:data?", raw_response),
        ],
    ) as inst:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # fail the test if any warning is raised
            values = inst.waveform_data

    assert values == [0.0571705, 0.123456, -0.0678901]


def test_waveform_data_parses_header_of_arbitrary_digit_length():
    """The block header's digit-count field must be read dynamically, not assumed
    to always total 10 characters."""
    data_str = ",".join(f"{i / 10:.6e}" for i in range(10, 35))
    n_digits = len(str(len(data_str)))
    header = f"#{n_digits}{len(data_str)}"

    with expected_protocol(
        KeysightMSOX4024A,
        [
            (b":waveform:format ASC", None),
            (b":waveform:data?", (header + data_str).encode()),
        ],
    ) as inst:
        values = inst.waveform_data

    assert values == [i / 10 for i in range(10, 35)]


def test_download_data_stops_acquisition_first():
    """download_data() must :stop the scope before touching :waveform settings,
    otherwise the requested point count may not be honored by the instrument."""
    data_str = "1.0,2.0,3.0"
    header = f"#{len(str(len(data_str)))}{len(data_str)}"

    with expected_protocol(
        KeysightMSOX4024A,
        [
            (b":stop", None),
            (b":waveform:source CHAN2", None),
            (b":waveform:points:mode NORM", None),
            (b":waveform:points 1000", None),
            (b":waveform:preamble?",
             b"4,0,3,1,1.000000e-06,-1.500000e-06,0,4.000000e-02,0,127"),
            (b":waveform:format ASC", None),
            (b":waveform:data?", (header + data_str).encode()),
        ],
    ) as inst:
        data, preamble = inst.download_data(source="channel2", points=1000)

    assert list(data) == [1.0, 2.0, 3.0]
    assert preamble["points"] == 3


def test_current_configuration_no_future_warning():
    """coupling/impedance map non-numeric SCPI strings ("AC"/"DC"/"LFR",
    "ONEM"/"FIFT"), so they need cast=str -- otherwise Instrument.control's
    default cast=float fails on every read and raises FutureWarning."""
    with expected_protocol(
        KeysightMSOX4024A,
        [
            (b":channel3:COUPling?", b"DC"),
            (b":channel3:IMPedance?", b"ONEM"),
        ],
    ) as inst:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            coupling = inst.ch3.coupling
            impedance = inst.ch3.impedance

    assert coupling == "dc"
    assert impedance == "onemeg"


def test_label_strips_quotes():
    """label's getter previously returned the raw quoted SCPI string (e.g. '"CH1"')
    instead of the stripped label, because get_process_list is only invoked for
    multi-token responses -- a single quoted label takes the get_process branch."""
    with expected_protocol(
        KeysightMSOX4024A,
        [(b":channel1:LABel?", b'"CH1"')],
    ) as inst:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            label = inst.ch1.label

    assert label == "CH1"
