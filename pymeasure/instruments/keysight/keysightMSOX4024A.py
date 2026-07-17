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
    """Implementation of a Keysight MSOX4024A Oscilloscope analog channel."""

    BOOLS = {True: 1, False: 0}

    bwlimit = Instrument.control(
        "BWLimit?", "BWLimit %d",
        """A boolean parameter that toggles the 20 MHz internal low-pass filter.""",
        validator=strict_discrete_set,
        values=BOOLS,
        map_values=True
    )

    coupling = Instrument.control(
        "COUPling?", "COUPling %s",
        """A string parameter that sets the input coupling: "ac", "dc", or "lfr"
        (low-frequency reject).""",
        validator=strict_discrete_set,
        values={"ac": "AC", "dc": "DC", "lfr": "LFR"},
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

    impedance = Instrument.control(
        "IMPedance?", "IMPedance %s",
        """A string parameter that sets the input impedance: "onemeg" (1 MΩ) or "fifty" (50 Ω).""",
        validator=strict_discrete_set,
        values={"onemeg": "ONEM", "fifty": "FIFT"},
        map_values=True,
        cast=str,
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
        """A string to label the channel. Labels with more than 10 characters are truncated.
        Lower-case characters are converted to upper case.""",
        cast=str,
        get_process=lambda v: str(v[1:-1]),
    )

    offset = Instrument.control(
        "OFFSet?", "OFFSet %f",
        """A float parameter for the vertical offset in Volts (value shown at screen center).
        The legal range depends on range and scale; out-of-range values are clamped."""
    )

    probe_attenuation = Instrument.control(
        "PROBe?", "PROBe %f",
        """A float parameter that specifies the probe attenuation factor (0.1 to 10000).""",
        validator=strict_range,
        values=[0.1, 10000]
    )

    range = Instrument.control(
        "RANGe?", "RANGe %f",
        """A float parameter for the full-scale vertical range in Volts."""
    )

    scale = Instrument.control(
        "SCALe?", "SCALe %f",
        """A float parameter for the vertical scale (units per division) in Volts."""
    )

    def __init__(self, instrument, number):
        self.instrument = instrument
        self.number = number

    def values(self, command, **kwargs):
        """Read a set of values from the instrument, prefixed with the channel selector."""
        return self.instrument.values(f":channel{self.number}:{command}", **kwargs)

    def ask(self, command):
        self.instrument.ask(f":channel{self.number}:{command}")

    def write(self, command):
        self.instrument.write(f":channel{self.number}:{command}")

    def setup(self, bwlimit=None, coupling=None, display=None, impedance=None, invert=None,
              label=None, offset=None, probe_attenuation=None, vertical_range=None, scale=None):
        """Set up the channel. Unspecified parameters are not modified.

        :param bwlimit: Boolean, enables the 20 MHz low-pass filter.
        :param coupling: "ac", "dc", or "lfr".
        :param display: Boolean, enables channel display.
        :param impedance: "onemeg" or "fifty".
        :param invert: Boolean, enables input signal inversion.
        :param label: Label string, max 10 ASCII characters.
        :param offset: Vertical offset in Volts.
        :param probe_attenuation: Probe attenuation factor (0.1 to 10000).
        :param vertical_range: Full-scale vertical range in Volts.
        :param scale: Units per division in Volts.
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
        if impedance is not None:
            self.impedance = impedance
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
        - "OFFS": vertical offset (float)
        - "RANG": vertical range (float)
        - "COUP": coupling — "AC", "DC", or "LFR" (str)
        - "IMP": input impedance (str)
        - "DISP": currently displayed (bool)
        - "BWL": bandwidth limit enabled (bool)
        - "INV": inverted (bool)
        - "UNIT": unit (str)
        - "PROB": probe attenuation (float)
        - "PROB:SKEW": skew factor (float)
        - "STYP": probe signal type (str)
        """

        # Using the instrument's ask method because Channel.ask() adds the prefix ":channelX:", and
        # to query the configuration details, we actually need to ask ":channelX?", without a
        # second ":"
        ch_setup_raw = self.instrument.ask(f":channel{self.number}?").strip("\n")

        # Format: :CHAN1:RANG +40.0E+00;OFFS +0.00000E+00;COUP DC;IMP ONEM;DISP 1;BWL 0;
        #         INV 0;LAB "1";UNIT VOLT;PROB +10E+00;PROB:SKEW +0.00E+00;STYP SING

        # Cut out the ":CHANx:" at beginning and split string
        ch_setup_splitted = ch_setup_raw[7:].split(";")

        # Create dict of setup parameters
        ch_setup_dict = dict(map(lambda v: v.split(" "), ch_setup_splitted))

        # Add "CHAN" key
        ch_setup_dict["CHAN"] = ch_setup_raw[5]

        # Convert values to specific type
        to_str = ["COUP", "IMP", "UNIT", "STYP"]
        to_bool = ["DISP", "BWL", "INV"]
        to_float = ["OFFS", "PROB", "PROB:SKEW", "RANG"]
        to_int = ["CHAN"]
        for key in ch_setup_dict:
            if key in to_str:
                ch_setup_dict[key] = str(ch_setup_dict[key])
            elif key in to_bool:
                ch_setup_dict[key] = (ch_setup_dict[key] == "1")
            elif key in to_float:
                ch_setup_dict[key] = float(ch_setup_dict[key])
            elif key in to_int:
                ch_setup_dict[key] = int(ch_setup_dict[key])
        return ch_setup_dict


class KeysightMSOX4024A(SCPIUnknownMixin, Instrument):
    """Represents the Keysight MSOX4024A 4-channel 200 MHz Mixed-Signal Oscilloscope.

    Refer to the Keysight InfiniiVision MSOX/DSOX4000A Programmer's Guide for details
    about using the lower-level methods to interact directly with the scope.

    .. code-block:: python

        scope = KeysightMSOX4024A(resource)
        scope.autoscale()
        scope.ch1.setup(coupling="dc", scale=0.5)
        scope.trigger_source = "channel1"
        scope.trigger_slope = "positive"
        scope.trigger_level = 1.0
        data, preamble = scope.download_data(source="channel1", points=10000)
        # ...
        scope.shutdown()

    Known issues:

    - The digitize command may time out (VI_ERROR_TMO) if follow-up commands are sent
      before digitize completes. Add a delay between digitize and the next command if needed.
    """

    BOOLS = {True: 1, False: 0}

    def __init__(self, adapter, name="Keysight MSOX4024A Oscilloscope", **kwargs):
        super().__init__(adapter, name, timeout=6000, **kwargs)
        self.ch1 = Channel(self, 1)
        self.ch2 = Channel(self, 2)
        self.ch3 = Channel(self, 3)
        self.ch4 = Channel(self, 4)

    #################
    # Channel setup #
    #################

    def autoscale(self):
        """Autoscale all displayed channels."""
        self.write(":autoscale")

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
        - "REF": reference position on screen (str)
        - "MAIN:RANG": full-scale timebase range in seconds (float)
        - "POS": trigger-to-reference interval in seconds (float)
        """
        return self._timebase()

    timebase_mode = Instrument.control(
        ":TIMebase:MODE?", ":TIMebase:MODE %s",
        """A string parameter for the timebase mode: "main", "window", "xy", or "roll".""",
        validator=strict_discrete_set,
        values={"main": "MAIN", "window": "WIND", "xy": "XY", "roll": "ROLL"},
        map_values=True,
        cast=str,
    )

    timebase_offset = Instrument.control(
        ":TIMebase:POSition?", ":TIMebase:REFerence CENTer;:TIMebase:POSition %f",
        """A float parameter for the time interval in seconds between the trigger event and
        the reference position (screen center by default)."""
    )

    timebase_range = Instrument.control(
        ":TIMebase:RANGe?", ":TIMebase:RANGe %f",
        """A float parameter for the full-scale horizontal time in seconds."""
    )

    timebase_scale = Instrument.control(
        ":TIMebase:SCALe?", ":TIMebase:SCALe %f",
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

    acquisition_mode = Instrument.control(
        ":ACQuire:MODE?", ":ACQuire:MODE %s",
        """A string parameter for the acquisition mode: "realtime" or "segmented".""",
        validator=strict_discrete_set,
        values={"realtime": "RTIM", "segmented": "SEGM"},
        map_values=True,
        cast=str,
    )

    def run(self):
        """ Starts repetitive acquisitions.

        This is the same as pressing the Run key on the front panel.
        """
        self.write(":run")

    def stop(self):
        """  Stops the acquisition. This is the same as pressing the Stop key on the front panel."""
        self.write(":stop")

    def single(self):
        """ Causes the instrument to acquire a single trigger of data.
        This is the same as pressing the Single key on the front panel. """
        self.write(":single")

    _digitize = Instrument.setting(
        ":DIGitize %s",
        """ Acquire waveforms according to the settings of the :ACQuire commands and specified
        source, as a string parameter that can take the following values: "channel1", "channel2", "channel3", "channel4",
        "function", "math", "fft", "abus", or "ext". """,
        validator=strict_discrete_set,
        values={
            "channel1": "CHAN1", "channel2": "CHAN2",
            "channel3": "CHAN3", "channel4": "CHAN4",
            "function": "FUNC", "math": "MATH",
            "fft": "FFT", "abus": "ABUS", "ext": "EXT",
        },
        map_values=True
    )

    def digitize(self, source: str):
        """Acquire waveforms per :ACQuire settings for the given source.

        Add a delay between digitize and follow-up commands to avoid timeout.

        :param source: "channel1"–"channel4", "function", "math", "fft", "abus", or "ext".
        """
        self._digitize = source

    def force_trigger(self):
     """Force the scope to trigger immediately, regardless of signal conditions.
    
        Sets trigger sweep to normal, arms the scope, then immediately fires the
        trigger — equivalent to pressing the Force Trigger button on the front panel.
        This is useful when the signal is difficult to trigger on automatically,
        such as noisy signals, slow drifting DC, or when you want to capture
        exactly when you decide, not when the signal meets a threshold.
    
     Usage::
        scope.force_trigger()
        ch1_data, preamble = scope.download_data(source="channel1", points=1000)
        """
     self.trigger_sweep = "normal"
     self.write(":SINGle")
     self.write(":TRIGger:FORce")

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
        "ext", or "line".""",
        validator=strict_discrete_set,
        values={
            "channel1": "CHAN1", "channel2": "CHAN2",
            "channel3": "CHAN3", "channel4": "CHAN4",
            "ext": "EXT", "line": "LINE",
        },
        map_values=True,
        cast=str,
    )

    trigger_slope = Instrument.control(
        ":TRIGger:EDGE:SLOPe?", ":TRIGger:EDGE:SLOPe %s",
        """A string parameter for the edge trigger slope: "positive", "negative",
        or "either".""",
        validator=strict_discrete_set,
        values={"positive": "POS", "negative": "NEG", "either": "EITH"},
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
        ":waveform:points:mode?", ":waveform:points:mode %s",
        """ A string parameter that sets the data record to be transferred with the waveform_data
         method. Can be "normal", "maximum", or "raw".""",
        validator=strict_discrete_set,
        values={"normal": "NORM", "maximum": "MAX", "raw": "RAW"},
        map_values=True,
        cast=str,
    )

    waveform_points = Instrument.control(
        ":waveform:points?", ":waveform:points %d",
        """An integer parameter for the number of waveform points to transfer (1–4,000,000).
        The oscilloscope may return fewer points than requested.""",
        validator=strict_range,
        values=[1, 4000000]
    )

    waveform_source = Instrument.control(
        ":waveform:source?", ":waveform:source %s",
        """ A string parameter that selects the analog channel, function, or reference waveform
        to be used as the source for the waveform methods. Can be "channel1", "channel2", "channel3", "channel4",
        "function", "fft", "wmemory1", "wmemory2", "wmemory3", "wmemory4", or "ext".""",
        validator=strict_discrete_set,
        values={"channel1": "CHAN1", "channel2": "CHAN2", "channel3": "CHAN3", "channel4": "CHAN4", "function": "FUNC", "fft": "FFT",
                "wmemory1": "WMEM1", "wmemory2": "WMEM2", "wmemory3": "WMEM3", "wmemory4": "WMEM4", "ext": "EXT"},
        map_values=True,
        cast=str,
    )
    waveform_format = Instrument.control(
        ":waveform:format?", ":waveform:format %s",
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
        self.write(":waveform:data?")
        raw = self.read()
        # Strip the IEEE-488.2 definite-length block header, e.g. "#800013957":
        # '#' + 1 digit giving the length of the byte-count field + that many digits.
        if raw.startswith("#"):
            n_digits = int(raw[1])
            raw = raw[2 + n_digits:]
        return [float(x) for x in raw.strip().split(",") if x.strip()]

    ################
    # System Setup #
    ################

    @property
    def system_setup(self):
        """A string property for the full oscilloscope setup in IEEE 488.2 format.
        Only set a string previously obtained from this property."""
        return self.ask(":system:setup?")

    @system_setup.setter
    def system_setup(self, setup_string):
        self.write(":system:setup " + setup_string)

    def clear_status(self):
        """Clear device status."""
        self.write("*CLS")

    def factory_reset(self):
        """Restore factory defaults (all user settings are cleared)."""
        self.write("*RST")

    def default_setup(self):
        """Restore default setup (some user preferences are preserved)."""
        self.write(":SYSTem:PRESet")

    def timebase_setup(self, mode=None, offset=None, horizontal_range=None, scale=None):
        """Set up the timebase. Unspecified parameters are not modified.

        :param mode: "main", "window", "xy", or "roll".
        :param offset: Trigger-to-reference offset in seconds.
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
        :param source: "channel1"–"channel4", "ext", or "line".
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

    def download_image(self, format_="png", color_palette="color"):
        """Return an image of the oscilloscope screen as a bytearray.

        :param format_: "bmp", "bmp8bit", or "png".
        :param color_palette: "color" or "grayscale".
        """
        query = f":DISPlay:DATA? {format_}, {color_palette}"
        # Using binary_values query because default interface does not support binary transfer
        img = self.binary_values(query, header_bytes=10, dtype=np.uint8)
        return bytearray(img)

    def capture(self, filename=None, path=None):
        # capture a screenshot from the scope and save it as a PNG file
        """Images are saved to ~/KEYSHIGH_Captures/ by default. That folder is created automatically if it does not exist yet
        
        :param filename: Name for the saved file without the .png extension. 
            If not specified, a timestamp is used automatically.
        :param path: override the save folder. 
            If not specified, defaults to ~/KEYSIGHT_Captures/.
            
        Usage::
            scope.capture()                                  saves as ~/KEYSIGHT_Captures/capture_yyyymmdd_HHMMSS.png
            scope.capture("ch2_sine")                        saves as ~/KEYSIGHT_Captures/ch2_sine.png
            scope.capture("ch2_sine", path = "/my/folder")   saves as /my/folder/ch2_sine.png
        """
        if path is None: 
            path = os.path.join(os.path.expanduser("~"), "KEYSIGHT_Captures") #default save location resolves to current user's home directory

        os.makedirs(path, exist_ok=True) #create the folder automatically if it does not already exist

        if filename is None: 
            filename = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}" #auto-generated filename with timestamp if not specefied 

        filepath = os.path.join(path, f"{filename}.png")

        img = self.download_image(format_="png", color_palette="color")

        with open(filepath, "wb") as f: 
            f.write(img)

        print(f"Saved: {filepath}")
        return filepath

    def download_data(self, source, points=62500):
        """ Get data from specified source of oscilloscope. Returned objects are a np.ndarray of
        data values (no temporal axis) and a dict of the waveform preamble, which can be used to
        build the corresponding time values for all data points.

        Multimeter will be stopped for proper acquisition.

        :param source: measurement source, can be "channel1", "channel2", "channel3", "channel4", "function", "fft",
            "wmemory1", "wmemory2", "wmemory3", "wmemory4", or "ext".
        :param points: integer number of points to acquire. Note that oscilloscope may return fewer
            points than specified, this is not an issue of this library. Can be 100, 250, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000,
            200000, 500000, 1000000, 2000000, 4000000.

        :return data_ndarray, waveform_preamble_dict: see waveform_preamble property for dict
            format.
        """
        # TODO: Consider downloading from multiple sources at the same time.
        self.stop()
        self.waveform_source = source
        self.waveform_points_mode = "normal"
        self.waveform_points = points

        preamble = self.waveform_preamble
        data_bytes = self.waveform_data
        return _round_to_sig_figs(data_bytes), preamble

    def save_csv(self, data, preamble, filename = None, path = None):
        """Download waveform data from the given source and save it as a CSV file
        with "time" and "voltage" columns.

        CSV files are saved to ~/KEYSIGHT_Captures/ by default. That folder is
        created automatically if it does not exist yet.

        :param source: measurement source, see download_data().
        :param points: number of points to acquire, see download_data().
        :param filename: Name for the saved file without the .csv extension.
            If not specified, a timestamp is used automatically.
        :param path: Override the save folder.
            If not specified, defaults to ~/KEYSIGHT_Captures/.

        :return: path to the saved CSV file.
        """
        
        time_axis = ((np.arange(len(data)) - preamble["xreference"]) * preamble["xincrement"] + preamble["xorigin"])
        time_axis = _round_to_sig_figs(time_axis)
        data = _round_to_sig_figs(data)

        if path is None:
            path = os.path.join(os.path.expanduser("~"), "KEYSIGHT_Captures")
        os.makedirs(path, exist_ok = True)

        if filename is None:
            filename = f"waveform_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        filepath = os.path.join(path, f"{filename}.csv")

        csv_data = np.column_stack((time_axis, data))
        np.savetxt(filepath, csv_data, delimiter = ",", header="time, voltage", comments="", fmt="%.5g")

        print(f"Saved: {filepath}")
        return filepath
   

    def _timebase(self):
        """
        Reads setup data from timebase and converts it to a more convenient dict of values.
        """
        tb_setup_raw = self.ask(":timebase?").strip("\n")

        # tb_setup_raw hat the following format:
        # :TIM:MODE MAIN;REF CENT;MAIN:RANG +1.00E-03;POS +0.0E+00

        # Cut out the ":TIM:" at beginning and split string
        tb_setup_splitted = tb_setup_raw[5:].split(";")

        # Create dict of setup parameters
        tb_setup = dict(map(lambda v: v.split(" "), tb_setup_splitted))

        # Convert values to specific type
        to_str = ["MODE", "REF"]
        to_float = ["MAIN:RANG", "POS"]
        for key in tb_setup:
            if key in to_str:
                tb_setup[key] = str(tb_setup[key])
            elif key in to_float:
                tb_setup[key] = float(tb_setup[key])
        return tb_setup

    def _waveform_preamble(self):
        """
        Reads waveform preamble and converts it to a more convenient dict of values.
        """
        vals = self.values(":waveform:preamble?")
        # Get values to dict
        vals_dict = dict(zip(["format", "type", "points", "count", "xincrement", "xorigin",
                              "xreference", "yincrement", "yorigin", "yreference"], vals))
        # Map element values
        format_map = {0: "BYTE", 1: "WORD", 4: "ASCII"}
        type_map = {0: "NORMAL", 1: "PEAK DETECT", 2: "AVERAGE", 3: "HRES"}
        vals_dict["format"] = format_map[int(vals_dict["format"])]
        vals_dict["type"] = type_map[int(vals_dict["type"])]

        # Correct types
        to_int = ["points", "count", "xreference", "yreference"]
        to_float = ["xincrement", "xorigin", "yincrement", "yorigin"]
        for key in vals_dict:
            if key in to_int:
                vals_dict[key] = int(vals_dict[key])
            elif key in to_float:
                vals_dict[key] = float(vals_dict[key])

        return vals_dict