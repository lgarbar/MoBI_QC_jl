# MoBI QC - Julia Implementation

A Julia implementation of multimodal biosignal quality control (QC) for ECG, EDA, and eye-tracking data from XDF files. This is a conversion of the original Python implementation with added support for Julia workflows.

**Based on**: https://github.com/childmindresearch/MOBI_QC

## Features

- **ECG Quality Control**: Preprocessing, heart rate extraction, signal quality metrics (kurtosis, power spectrum distribution, baseline power, SNR)
- **EDA Quality Control**: SCL stability analysis, SCR detection, signal integrity checks, trend analysis
- **Eye-Tracking Quality Control**: Blink detection, off-screen filtering, pupil validity statistics, data consistency checks
- **XDF File Support**: Native XDF file reading and processing via Julia
- **Event-Based Analysis**: Extract and analyze data for specific experimental events/conditions

## Project Structure

```
MoBI_QC_jl/
├── XDF.jl              # XDF file reading module
├── XDF_proc.jl         # XDF data processing utilities
├── utils.jl            # Common utilities (data import, processing, event extraction)
├── ecg_qc.jl           # ECG quality control module
├── eda_qc.jl           # EDA quality control module
├── et_qc.jl            # Eye-tracking quality control module
├── ecg_qc.py           # Original Python implementation (reference)
├── eda_qc.py           # Original Python implementation (reference)
├── et_qc.py            # Original Python implementation (reference)
├── utils.py            # Original Python implementation (reference)
└── README.md           # This file
```

## Dependencies

### Julia Packages

Install the following Julia packages:

```julia
using Pkg
Pkg.add("DataFrames")
Pkg.add("Statistics")
Pkg.add("EzXML")
Pkg.add("Dates")
Pkg.add("TimeZones")
Pkg.add("Interpolations")
Pkg.add("CSV")
Pkg.add("Plots")
Pkg.add("PyCall")
```

### Python Dependencies (via PyCall)

The Julia modules use `PyCall.jl` to interface with Python libraries for signal processing:

```bash
pip install neurokit2 scipy matplotlib pandas
```

Make sure Julia's Python interpreter is properly configured. You can verify this with:

```julia
using PyCall
pyimport("numpy").__version__  # Should work without errors
```

## Usage

### ECG Quality Control

```julia
using ECG_QC

# Basic usage with automatic stimulus loading
vars, fig, ecg_df, error = ECG_QC.ecg_qc("path/to/file.xdf", event="Nasa")

# With explicit stimulus dataframe
stim_df = CSV.read("path/to/stim.csv", DataFrame)
vars, fig, ecg_df, error = ECG_QC.ecg_qc("path/to/file.xdf"; 
                                          stim_df=stim_df, 
                                          event="Nasa",
                                          outpath="output_ecg.csv")
```

### EDA Quality Control

```julia
using EDA_QC

# Basic usage
vars, slope_fig, report_fig, ps_df, error = EDA_QC.eda_qc("path/to/file.xdf", event="Nasa")

# With custom output
vars, slope_fig, report_fig, ps_df, error = EDA_QC.eda_qc("path/to/file.xdf";
                                                           event="Nasa",
                                                           outpath="output_eda.csv")
```

### Eye-Tracking Quality Control

```julia
using ET_QC
using Utils

# Load stimulus data
stim_df = Utils.import_stim_data("path/to/file.xdf")

# Run QC
vars, et_df, error = ET_QC.et_qc("path/to/file.xdf", stim_df; event="Nasa")

# Results include:
# - Sampling rate
# - Blink percentage
# - Off-screen percentage  
# - Overall validity percentages
# - Pupil statistics for left and right eyes
```

## Data Import Functions

### Basic Data Importers

```julia
using Utils

# Import physiological (OpenSignals) data
physio_df = Utils.import_physio_data("file.xdf")

# Import ECG data (extracts ECG column from physio data)
ecg_col, ecg_df = Utils.import_ecg_data("file.xdf")

# Import EEG data
eeg_df = Utils.import_eeg_data("file.xdf")

# Import eye-tracking data
et_df = Utils.import_et_data("file.xdf")

# Import stimulus/event markers
stim_df = Utils.import_stim_data("file.xdf")
```

### Processing Functions

```julia
using Utils

# Get stream names and mapping
stream_names = Utils.get_stream_names(xdf_dict)

# Get effective sampling rate
fs = Utils.get_sampling_rate(df)

# Extract data for specific event
event_df = Utils.get_event_data("EventName", data_df, stim_df)

# Align and resample two dataframes
aligned_df = Utils.align_and_resample(df1, df2; srate=30.0)

# Calculate data durations
durations = Utils.get_durations(xdf_path, "task", stim_df, df_map, error_map)
```

## Output

Each QC module returns a dictionary containing quality metrics:

### ECG Metrics
- `sampling_rate`: Effective sampling rate (Hz)
- `average_heart_rate`: Mean heart rate (bpm)
- `kurtosis_SQI`: Kurtosis-based signal quality index
- `power_spectrum_distribution_SQI`: PSD quality metric
- `relative_baseline_power_sqi`: Baseline power quality metric
- `SNR`: Signal-to-noise ratio (dB)

### EDA Metrics
- `sampling_rate`: Effective sampling rate (Hz)
- `signal_integrity_check`: Data validity percentage (%)
- `average_scl`: Mean skin conductance level (mS)
- `scl_sd`: SCL standard deviation (mS)
- `scl_cv`: SCL coefficient of variation (%)
- `average_scr_amplitude`: Mean SCR amplitude (mS)
- `scr_validity`: Valid SCR percentage (%)
- `snr`: Signal-to-noise ratio (dB)

### Eye-Tracking Metrics
- `sampling_rate`: Effective sampling rate (Hz)
- `blink_perc`: Percentage of data classified as blinks (%)
- `off_screen_perc`: Percentage of off-screen data (%)
- `invalid_perc`: Total percentage of invalid data (%)
- `valid_perc`: Percentage of valid data (%)
- `pupil_stats`: Dictionary with left/right pupil validity statistics

## Future Enhancements

- [ ] NWB (NeuroData Without Borders) file support
- [ ] Additional QC metrics for other modalities (e.g., respiration, temperature)
- [ ] Pure Julia implementations of signal processing (to reduce PyCall dependencies)
- [ ] Interactive plotting with Makie.jl instead of matplotlib
- [ ] Batch processing utilities for multiple files
- [ ] Configuration file support for experiment-specific parameters
- [ ] Detailed validation reports (HTML/PDF output)

## Notes

### PyCall Integration

Some modules use `PyCall.jl` to access Python libraries like `neurokit2` that don't have direct Julia equivalents. If you prefer pure Julia implementations:

- Consider using `DSP.jl` for signal processing
- Use `Peaks.jl` for peak detection
- Replace `neurokit2` calls with equivalent Julia implementations

### ECG Processing

The ECG module relies on `neurokit2.ecg_process()` via PyCall. This provides:
- R-peak detection
- Heart rate calculation
- ECG signal filtering and cleaning

### EDA Processing

The EDA module uses `neurokit2.eda_process()` which provides:
- SCL/SCR decomposition
- SCR detection and peak finding
- Signal cleaning and preprocessing

## Known Limitations

1. **Plotting**: Currently outputs plot file paths as strings. Full matplotlib integration via PyCall requires additional setup.
2. **Configuration**: The `default_event.json` file referenced in the original Python code should be in the same directory or specified explicitly.
3. **NWB Support**: Not yet implemented. Will be added in a future version.
4. **PyCall Dependency**: NeuroKit2 signal processing currently requires PyCall. Pure Julia alternatives will be explored.

## Contributing

When converting additional Python features:
1. Maintain API compatibility where possible
2. Document PyCall dependencies clearly
3. Consider pure Julia alternatives for future maintenance
4. Add tests for new modules

## License

Same as the original Python implementation.

## References

- Original Python implementation: See `.py` files in this directory
- NeuroKit2 Documentation: https://neurokit2.readthedocs.io/
- Julia XDF Reader: XDF.jl module (Clemens Brunner)
- XDF Format Specification: https://github.com/sccn/xdf
