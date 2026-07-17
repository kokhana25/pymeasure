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
import logging
import os
import time 
import numpy as np

from datetime import datetime
from pymeasure.instruments import Instrument, SCPIUnknownMixin
from pymeasure.instruments.validators import strict_discrete_set, strict_range

log = logging.getLogger(__name__)
log.addHandler(logging.NullHandler())


def _round_to_sig_figs(values, sig_figs=5):
    """Round each value in an array to the given number of significant figures."""
    values = np.asarray(values, dtype=float)
    with np.errstate(divide="ignore"):
        magnitude = np.where(values != 0, np.floor(np.log10(np.abs(values))), 0)
    factor = 10 ** (sig_figs - 1 - magnitude)
    return np.round(values * factor) / factor


class Channel:
    """Implementation of a Rigol DS1054Z Oscilloscope analog channel."""

    BOOLS = {True: 1, False: 0}

    bwlimit = Instrument.control(
        "BWLimit?", "BWLimit %s",
        """A boolean parameter that toggles the 20 MHz internal low-pass filter.""",
        validator=strict_discrete_set,
        values={True: "20M", False: "OFF"},
        map_values=True,
        cast=str,
    )

    coupling = Instrument.control(
        "COUPling?", "COUPling %s",
        """A string parameter that sets the input coupling: "ac", "dc", or "gnd"
        (ground). Note: "gnd" replaces the "lfr" option available on Keysight scopes.""",
        validator=strict_discrete_set,
        values={"ac": "AC", "dc": "DC", "gnd": "GND"},
        map_values=True,
        cast=str,
    )

    display = Instrument.control(
        "DISPlay?", "DISPlay %d",
        """A boolean parameter that toggles the channel display.""",
        validator=strict_discrete_set,
        values=BOOLS,
        map_values=True
    )

    invert = Instrument.control(
        "INVert?", "INVert %d",
        """A boolean parameter that toggles the inversion of the input signal.""",
        validator=strict_discrete_set,
        values=BOOLS,
        map_values=True
    )

    label = Instrument.control(
        "LABel?", 'LABel "%s"',
        """A string to label the channel. Labels with more than 4 characters are truncated.""",
        cast=str,
        get_process=lambda v: str(v[1:-1]),
    )

    offset = Instrument.control(
        "OFFSet?", "OFFSet %f",
        """A float parameter for the vertical offset in Volts (value shown at screen center).
        The legal range depends on scale; out-of-range values are clamped."""
    )

    probe_attenuation = Instrument.control(
        "PROBe?", "PROBe %f",
        """A float parameter that specifies the probe attenuation factor.""",
        validator=strict_range,
        values=[0.01, 1000]
    )

    range = Instrument.control(
        "RANGe?", "RANGe %f",
        """A float parameter for the full-scale vertical range in Volts."""
    )

    scale = Instrument.control(
        "SCALe?", "SCALe %f",
        """A float parameter for the vertical scale (Volts per division)."""
    )

    def __init__(self, instrument, number):
        self.instrument = instrument
        self.number = number

    def values(self, command, **kwargs):
        """Read a set of values from the instrument, prefixed with the channel selector."""
        return self.instrument.values(f":CHANnel{self.number}:{command}", **kwargs)

    def ask(self, command):
        self.instrument.ask(f":CHANnel{self.number}:{command}")

    def write(self, command):
        self.instrument.write(f":CHANnel{self.number}:{command}")

    def setup(self, bwlimit=None, coupling=None, display=None, invert=None,
              label=None, offset=None, probe_attenuation=None, vertical_range=None, scale=None):
        """Set up the channel. Unspecified parameters are not modified.

        :param bwlimit: Boolean, enables the 20 MHz low-pass filter.
        :param coupling: "ac", "dc", or "gnd".
        :param display: Boolean, enables channel display.
        :param invert: Boolean, enables input signal inversion.
        :param label: Label string, max 4 ASCII characters.
        :param offset: Vertical offset in Volts.
        :param probe_attenuation: Probe attenuation factor.
        :param vertical_range: Full-scale vertical range in Volts.
        :param scale: Volts per division.
        """
        if vertical_range is not None and scale is not None:
            log.warning(
                'Both "vertical_range" and "scale" are specified. "scale" takes priority.')

        if probe_attenuation is not None:
            self.probe_attenuation = probe_attenuation
        if bwlimit is not None:
            self.bwlimit = bwlimit
        if coupling is not None:
            self.coupling = coupling
        if display is not None:
            self.display = display
        if invert is not None:
            self.invert = invert
        if label is not None:
            self.label = label
        if offset is not None:
            self.offset = offset
        if vertical_range is not None:
            self.range = vertical_range
        if scale is not None:
            self.scale = scale

    @property
    def current_configuration(self):
        """Read channel configuration as a dict with keys:

        - "CHAN": channel number (int)
        - "BWL": bandwidth limit — "OFF" or "20M" (str)
        - "COUP": coupling — "AC", "DC", or "GND" (str)
        - "DISP": currently displayed (bool)
        - "INV": inverted (bool)
        - "OFFS": vertical offset (float)
        - "PROB": probe attenuation (float)
        - "RANG": vertical range (float)
        - "SCAL": vertical scale (float)
        - "UNIT": unit (str)
        - "IMP": input impedance - always 1MOhm 
        """
        return {
            "CHAN": self.number,
            "BWL": "20M" if self.bwlimit else "OFF", 
            "COUP": self.coupling.upper(), 
            "DISP": self.display, 
            "INV": self.invert, 
            "OFFS": self.offset, 
            "PROB": self.probe_attenuation, 
            "RANG": self.range, 
            "SCAL": self.scale, 
            "IMP": "1MOhm",
        }


class DS1054Z(SCPIUnknownMixin, Instrument):
    """Represents the Rigol DS1054Z 4-channel 50 MHz Digital Oscilloscope.

    This driver uses the same Python interface as the KeysightMSOX4024A driver.
    Refer to the Rigol DS1000Z Programming Guide for SCPI details.

    .. code-block:: python

        scope = DS1054Z(resource)
        scope.autoscale()
        scope.ch1.setup(coupling="dc", scale=0.5)
        scope.trigger_source = "channel1"
        scope.trigger_slope = "positive"
        scope.trigger_level = 1.0
        data, preamble = scope.download_data(source="channel1", points=1200)
        # ...
        scope.shutdown()

    Key differences from KeysightMSOX4024A:
    - coupling uses "gnd" instead of "lfr"
    - timebase_mode supports "main", "xy", "roll" (no "window")
    - trigger_source uses "acline" instead of "line"
    - digitize() uses :STOP instead of :DIGitize (no native command on DS1054Z)
    - download_image() always returns BMP; format_ and color_palette are ignored
    - waveform_points max is 1200 in normal mode, up to 12M in raw mode
    - No system_setup property (not supported on DS1054Z)
    """

    BOOLS = {True: 1, False: 0}

    def __init__(self, adapter, name="Rigol DS1054Z Oscilloscope", **kwargs):
        super().__init__(adapter, name, timeout=15000, **kwargs)
        self.ch1 = Channel(self, 1)
        self.ch2 = Channel(self, 2)
        self.ch3 = Channel(self, 3)
        self.ch4 = Channel(self, 4)

    #################
    # Channel setup #
    #################

    def autoscale(self):
        """Autoscale all displayed channels."""
        self.write(":AUToscale")

    def ch(self, channel_number):
        """Return the Channel object for the given channel number (1–4)."""
        channels = {1: self.ch1, 2: self.ch2, 3: self.ch3, 4: self.ch4}
        if channel_number not in channels:
            raise ValueError("Invalid channel number. Must be 1, 2, 3, or 4.")
        return channels[channel_number]

    ##################
    # Timebase Setup #
    ##################

    @property
    def timebase(self):
        """Read timebase setup as a dict with keys:

        - "MODE": timebase mode (str)
        - "OFFS": horizontal offset in seconds (float)
        - "SCAL": seconds per division (float)
        """
        return self._timebase()

    timebase_mode = Instrument.control(
        ":TIMebase:MODE?", ":TIMebase:MODE %s",
        """A string parameter for the timebase mode: "main", "xy", or "roll".
        Note: "window" mode is not supported on the DS1054Z.""",
        validator=strict_discrete_set,
        values={"main": "MAIN", "xy": "XY", "roll": "ROLL"},
        map_values=True,
        cast=str,
    )

    timebase_offset = Instrument.control(
        ":TIMebase:OFFSet?", ":TIMebase:OFFSet %e",
        """A float parameter for the horizontal offset in seconds between the trigger
        event and the screen center."""
    )

    @property
    def timebase_range(self):
        """A float parameter for the full-scale horizontal time in seconds.
        Computed as timebase_scale * 12 (the DS1054Z has 12 horizontal divisions)."""
        return self.timebase_scale * 12

    @timebase_range.setter
    def timebase_range(self, value):
        self.timebase_scale = value / 12

    timebase_scale = Instrument.control(
        ":TIMebase:SCALe?", ":TIMebase:SCALe %e",
        """A float parameter for the horizontal scale (seconds per division)."""
    )

    ###############
    # Acquisition #
    ###############

    acquisition_type = Instrument.control(
        ":ACQuire:TYPE?", ":ACQuire:TYPE %s",
        """A string parameter for the acquisition type: "normal", "average",
        "hresolution", or "peak".""",
        validator=strict_discrete_set,
        values={"normal": "NORM", "average": "AVER", "hresolution": "HRES", "peak": "PEAK"},
        map_values=True,
        cast=str,
    )

    def run(self):
        """Start repetitive acquisitions (equivalent to pressing Run)."""
        self.write(":RUN")

    def stop(self):
        """Stop the acquisition (equivalent to pressing Stop)."""
        self.write(":STOP")

    def single(self):
        """Acquire a single trigger of data (equivalent to pressing Single)."""
        self.write(":SINGle")

    def digitize(self, source: str):
        """Stop acquisition and select the waveform source for readout.

        Equivalent to the Keysight :DIGitize command — freezes the display and
        prepares the specified channel for waveform download. The DS1054Z has no
        native :DIGitize command; this sets the waveform source then calls :STOP.

        :param source: "channel1"–"channel4" or "math".
        """
        self.waveform_source = source
        self.write(":STOP")

    def force_trigger(self):
        """Force the scope to trigger immediately, regardless of signal conditions.

        Sets trigger sweep to normal, arms for a single acquisition, then fires
        the trigger — equivalent to pressing Force on the front panel.

        Usage::
            scope.force_trigger()
            ch1_data, preamble = scope.download_data(source="channel1", points=1200)
        """
        self.trigger_sweep = "normal"
        self.write(":SINGle")
        self.write(":TFORce")

    ###########
    # Trigger #
    ###########

    trigger_sweep = Instrument.control(
        ":TRIGger:SWEep?", ":TRIGger:SWEep %s",
        """A string parameter for the trigger sweep mode: "auto", "normal", or "single".""",
        validator=strict_discrete_set,
        values={"auto": "AUTO", "normal": "NORM", "single": "SING"},
        map_values=True,
        cast=str,
    )

    trigger_source = Instrument.control(
        ":TRIGger:EDGE:SOURce?", ":TRIGger:EDGE:SOURce %s",
        """A string parameter for the edge trigger source: "channel1"–"channel4",
        "ext", or "acline". Note: "acline" replaces the "line" option on Keysight scopes.""",
        validator=strict_discrete_set,
        values={
            "channel1": "CHAN1", "channel2": "CHAN2",
            "channel3": "CHAN3", "channel4": "CHAN4",
            "ext": "EXT", "acline": "ACL",
        },
        map_values=True,
        cast=str,
    )

    trigger_slope = Instrument.control(
        ":TRIGger:EDGE:SLOPe?", ":TRIGger:EDGE:SLOPe %s",
        """A string parameter for the edge trigger slope: "positive", "negative",
        or "either" (rise and fall).""",
        validator=strict_discrete_set,
        values={"positive": "POS", "negative": "NEG", "either": "RFAL"},
        map_values=True,
        cast=str,
    )

    trigger_level = Instrument.control(
        ":TRIGger:EDGE:LEVel?", ":TRIGger:EDGE:LEVel %f",
        """A float parameter for the edge trigger threshold level in Volts."""
    )

    ############
    # Waveform #
    ############

    waveform_points_mode = Instrument.control(
        ":WAVeform:MODE?", ":WAVeform:MODE %s",
        """A string parameter for the waveform data record: "normal", "maximum", or "raw".
        In normal mode, up to 1200 points are available.""",
        validator=strict_discrete_set,
        values={"normal": "NORM", "maximum": "MAX", "raw": "RAW"},
        map_values=True,
        cast=str,
    )

    waveform_points = Instrument.control(
        ":WAVeform:POINts?", ":WAVeform:POINts %d",
        """An integer parameter for the number of waveform points to transfer.
        Maximum is 1200 in normal mode or up to 12,000,000 in raw mode.""",
        validator=strict_range,
        values=[1, 12000000]
    )

    waveform_source = Instrument.control(
        ":WAVeform:SOURce?", ":WAVeform:SOURce %s",
        """A string parameter for the waveform source: "channel1"–"channel4" or "math".""",
        validator=strict_discrete_set,
        values={
            "channel1": "CHAN1", "channel2": "CHAN2",
            "channel3": "CHAN3", "channel4": "CHAN4",
            "math": "MATH",
        },
        map_values=True,
        cast=str,
    )

    waveform_format = Instrument.control(
        ":WAVeform:FORMat?", ":WAVeform:FORMat %s",
        """A string parameter for the waveform data format: "ascii", "word", or "byte".
        Words are transmitted big-endian by default.""",
        validator=strict_discrete_set,
        values={"ascii": "ASC", "word": "WORD", "byte": "BYTE"},
        map_values=True,
        cast=str,
    )

    @property
    def waveform_preamble(self):
        """Read preamble information for the selected waveform source as a dict with keys:

        - "format": "BYTE", "WORD", or "ASCII" (str)
        - "type": "NORMAL", "PEAK DETECT", "AVERAGE", or "HRES" (str)
        - "points": number of data points transferred (int)
        - "count": always 1 (int)
        - "xincrement": time difference between data points in seconds (float)
        - "xorigin": time of first data point in memory (float)
        - "xreference": data point index associated with xorigin (int)
        - "yincrement": voltage difference between data points (float)
        - "yorigin": voltage at screen center (float)
        - "yreference": data point index associated with yorigin (int)
        """
        return self._waveform_preamble()

    @property
    def waveform_data(self):
        """Read the ASCII waveform data as a list of float sample values."""
        self.waveform_format = "ascii"
        time.sleep(1.0)
        # Flush any leftover bytes in the buffer before sending the command
        # (stray bytes from a prior query otherwise get prepended to this response)
        try:
            self.adapter.connection.clear()
        except Exception:
            pass
        self.write(":WAVeform:DATA?")
        time.sleep(1.0)
        raw = self.read()
        # Strip TMC block header from first element if present (e.g. "#8000001200")
        if raw.startswith("#"):
            n_digits = int(raw[1])
            raw = raw[2 + n_digits:]
        return [float(x) for x in raw.strip().split(",") if x.strip()]

    ################
    # System Setup #
    ################

    def clear_status(self):
        """Clear device status."""
        self.write("*CLS")

    def factory_reset(self):
        """Restore factory defaults (all user settings are cleared)."""
        self.write("*RST")

    def default_setup(self):
        """Restore default setup."""
        self.write(":SYSTem:PRESet")

    def timebase_setup(self, mode=None, offset=None, horizontal_range=None, scale=None):
        """Set up the timebase. Unspecified parameters are not modified.

        :param mode: "main", "xy", or "roll".
        :param offset: Horizontal offset in seconds.
        :param horizontal_range: Full-scale horizontal range in seconds.
        :param scale: Seconds per division.
        """
        if mode is not None:
            self.timebase_mode = mode
        if offset is not None:
            self.timebase_offset = offset
        if horizontal_range is not None:
            self.timebase_range = horizontal_range
        if scale is not None:
            self.timebase_scale = scale

    def trigger_setup(self, sweep=None, source=None, slope=None, level=None):
        """Set up the edge trigger. Unspecified parameters are not modified.

        :param sweep: "auto", "normal", or "single".
        :param source: "channel1"–"channel4", "ext", or "acline".
        :param slope: "positive", "negative", or "either".
        :param level: Trigger threshold in Volts.
        """
        if sweep is not None:
            self.trigger_sweep = sweep
        if source is not None:
            self.trigger_source = source
        if slope is not None:
            self.trigger_slope = slope
        if level is not None:
            self.trigger_level = level

    def download_image(self, format_="bmp", color_palette="color"):
        """Return an image of the oscilloscope screen as a bytearray.

        Note: The DS1054Z only supports BMP format. The format_ and color_palette
        parameters are accepted for API compatibility with KeysightMSOX4024A but are ignored.
        """
        import time 
        
        # Flush any leftover bytes in the buffer before sending the command
        try:
            self.adapter.connection.clear()
        except Exception:
            pass
        time.sleep(0.5)
        self.write(":DISPlay:DATA?")
        time.sleep(2.0)

        # Read the 11-byte TMC block header to get the exact image byte count
        first = self.adapter.connection.read_bytes(11)
        n_digits = int(chr(first[1]))
        data_len = int(first[2:2 + n_digits])
        
        # Read exactly that many bytes
        raw = self.adapter.connection.read_bytes(data_len)
        return bytearray(raw)

    def capture(self, filename=None, path=None):
        """Capture a screenshot from the scope and save it as a BMP file.

        Images are saved to ~/RIGOL_Captures/ by default. That folder is created
        automatically if it does not exist yet.

        :param filename: Name for the saved file without the .bmp extension.
            If not specified, a timestamp is used automatically.
        :param path: Override the save folder.
            If not specified, defaults to ~/RIGOL_Captures/.

        Usage::
            scope.capture()                                  saves as ~/RIGOL_Captures/capture_yyyymmdd_HHMMSS.bmp
            scope.capture("ch1_sine")                        saves as ~/RIGOL_Captures/ch1_sine.bmp
            scope.capture("ch1_sine", path="/my/folder")     saves as /my/folder/ch1_sine.bmp
        """
        if path is None:
            path = os.path.join(os.path.expanduser("~"), "RIGOL_Captures")

        os.makedirs(path, exist_ok=True)

        if filename is None:
            filename = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        filepath = os.path.join(path, f"{filename}.bmp")

        img = self.download_image()

        with open(filepath, "wb") as f:
            f.write(img)

        print(f"Saved: {filepath}")
        return filepath

    def download_data(self, source, points=1200):
        """Get data from specified source of oscilloscope. Returns a numpy array of
        data values and a dict of the waveform preamble, which can be used to build
        the corresponding time values for all data points.

        The scope will be stopped for proper acquisition.

        :param source: "channel1"–"channel4" or "math".
        :param points: Number of points to acquire. In normal mode the maximum is 1200.
            Use waveform_points_mode = "raw" with a higher value for deep-memory captures.

        :return data_ndarray, waveform_preamble_dict: see waveform_preamble property for
            dict format.
        """
        self.write(":STOP")
        self.waveform_source = source
        self.waveform_points_mode = "normal"
        self.waveform_points = points
        time.sleep(0.5)
        preamble = self.waveform_preamble
        data_bytes = self.waveform_data
        return _round_to_sig_figs(data_bytes), preamble

    def save_csv(self, data, preamble, filename = None, path = None):
        """Data downloaded as np array from the given source saved as a csv file
        with "time" and "voltage" columns. 
        
        CSV files are saved to ~/RIGOL_Captures/ by default. That folder is 
        created automatically if it does not exist yet. 
        
        :param source: measurement source, see download_data()
        :param points: number of points to acquire, see download_data()
        : param filename: Name for the saved file without the .csv extension. 
            If not specified, a timestamp is used automatically. 
        : param path: Override the save folder. 
            If not specified, defaults to ~/RIGOL_Captures/. 
            
        :return: path to the saved CSV file. 
        """

        time_axis = ((np.arange(len(data)) - preamble["xreference"]) * preamble["xincrement"] + preamble["xorigin"])
        time_axis = _round_to_sig_figs(time_axis)
        data = _round_to_sig_figs(data)

        if path is None:
            path = os.path.join(os.path.expanduser("~"), "RIGOL_Captures")
        os.makedirs(path, exist_ok = True)

        if filename is None:
            filename = f"waveform_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        filepath = os.path.join(path, f"{filename}.csv")

        csv_data = np.column_stack((time_axis, data))
        np.savetxt(filepath, csv_data, delimiter = ",", header = "time, voltage", comments = "", fmt = "%.5g")

        print(f"Saved: {filepath}")
        return filepath


    def _timebase(self):
        """Read timebase setup and return as a dict."""
        tb_setup = {}
        tb_setup["MODE"] = str(self.ask(":TIMebase:MODE?").strip())
        tb_setup["OFFS"] = float(self.ask(":TIMebase:OFFSet?").strip())
        tb_setup["SCAL"] = float(self.ask(":TIMebase:SCALe?").strip())
        return tb_setup

    def _waveform_preamble(self):
        """Read waveform preamble and convert to a dict of values."""
        vals = self.values(":WAVeform:PREamble?")
        vals_dict = dict(zip(
            ["format", "type", "points", "count", "xincrement", "xorigin",
             "xreference", "yincrement", "yorigin", "yreference"], vals
        ))
        format_map = {0: "BYTE", 1: "WORD", 2: "ASCII"}
        type_map = {0: "NORMAL", 1: "PEAK DETECT", 2: "AVERAGE", 3: "HRES"}
        vals_dict["format"] = format_map[int(vals_dict["format"])]
        vals_dict["type"] = type_map[int(vals_dict["type"])]

        to_int = ["points", "count", "xreference", "yreference"]
        to_float = ["xincrement", "xorigin", "yincrement", "yorigin"]
        for key in vals_dict:
            if key in to_int:
                vals_dict[key] = int(vals_dict[key])
            elif key in to_float:
                vals_dict[key] = float(vals_dict[key])
        return vals_dict
