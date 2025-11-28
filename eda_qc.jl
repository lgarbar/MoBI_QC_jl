module EDA_QC

using DataFrames
using Statistics
using Printf
using PyCall
using Plots

include("utils.jl")

# Import Python's neurokit2 and scipy
const nk = PyNULL()
const scipy_signal = PyNULL()

function __init__()
    copy!(nk, pyimport("neurokit2"))
    copy!(scipy_signal, pyimport("scipy.signal"))
end

export eda_qc, eda_preprocess, eda_signal_integrity_check, scl_stability,
       scr_amplitudes, eda_snr, scl_trend_analysis, eda_report_plot

"""
    eda_signal_integrity_check(eda_df::DataFrame, eda_col::String)

Check for missing values in EDA data and return percentage validity.
"""
function eda_signal_integrity_check(eda_df::DataFrame, eda_col::String)
    count_nan = sum(ismissing.(eda_df[!, eda_col])) + sum(isnan.(eda_df[!, eda_col]))
    eda_validity = 100.0 - (count_nan / nrow(eda_df)) * 100
    return eda_validity
end

"""
    eda_preprocess(eda_df::DataFrame, eda_sampling_rate::Float64, eda_col::String)

Preprocess EDA signal using NeuroKit2 (via PyCall).
"""
function eda_preprocess(eda_df::DataFrame, eda_sampling_rate::Float64, eda_col::String)
    eda_signal = vec(Matrix(eda_df[!, eda_col]))
    
    # Call neurokit2.eda_process via PyCall
    result = nk.eda_process(eda_signal, sampling_rate=eda_sampling_rate, method="neurokit")
    
    # result is a tuple: (signals_df, info_dict)
    signals_py = result[1]
    info_py = result[2]
    
    # Convert PyObject to Julia DataFrames
    signals = DataFrame(signals_py)
    info = Dict(info_py)
    
    return signals, info
end

"""
    scl_stability(scl::Vector)

Calculate SCL statistics: average, standard deviation, and coefficient of variation.
"""
function scl_stability(scl::Vector)
    scl_array = convert(Vector{Float64}, scl)
    average_scl = mean(scl_array)
    scl_sd = std(scl_array)
    scl_cv = (scl_sd / average_scl) * 100
    
    return average_scl, scl_sd, scl_cv
end

"""
    scr_amplitudes(info::Dict)

Calculate average SCR amplitude and validity percentage.
"""
function scr_amplitudes(info::Dict)
    scr_amp_list = get(info, "SCR_Amplitude", [])
    
    if isa(scr_amp_list, PyObject)
        scr_amp_list = convert(Vector, scr_amp_list)
    end
    
    # Filter out NaN values
    valid_amplitudes = [amp for amp in scr_amp_list if !ismissing(amp) && !isnan(amp)]
    
    if isempty(valid_amplitudes)
        return NaN, NaN
    end
    
    average_scr_amplitude = mean(valid_amplitudes)
    
    # Count valid amplitudes (between 0.01 and 3.0)
    count_valid = sum(1 for amp in valid_amplitudes if 0.01 < amp < 3.0)
    scr_amplitude_validity = 100.0 - (length(valid_amplitudes) - count_valid) / length(valid_amplitudes) * 100
    
    return average_scr_amplitude, scr_amplitude_validity
end

"""
    eda_snr(eda_signals::DataFrame, eda_df::DataFrame, eda_sampling_rate::Float64, eda_col::String)

Calculate Signal-to-Noise Ratio of EDA signal.
"""
function eda_snr(eda_signals::DataFrame, eda_df::DataFrame, eda_sampling_rate::Float64, eda_col::String)
    if !hasproperty(eda_signals, Symbol("EDA_Raw")) || !hasproperty(eda_signals, Symbol("EDA_Clean"))
        return NaN
    end
    
    eda_raw = vec(Matrix(eda_signals[!, "EDA_Raw"]))
    eda_clean = vec(Matrix(eda_signals[!, "EDA_Clean"]))
    
    signal_power = var(eda_clean)
    
    noise_signal = eda_raw .- eda_clean
    noise_power = var(noise_signal)
    
    snr = 10 * log10(signal_power / noise_power)
    
    return Float64(snr)
end

"""
    scl_trend_analysis(eda_signals::DataFrame, eda_df::DataFrame, eda_sampling_rate::Float64, subject::String)

Analyze SCL trend by calculating slopes and rolling means.
"""
function scl_trend_analysis(eda_signals::DataFrame, eda_df::DataFrame, 
                           eda_sampling_rate::Float64, subject::String)
    
    scl_df = DataFrame(
        EDA_Tonic = vec(Matrix(eda_signals[!, "EDA_Tonic"])),
        lsl_timestamp = eda_df[!, "lsl_timestamp"]
    )
    
    # Calculate slope of SCL
    scl_df[!, "EDA_Tonic_Slope"] = [
        i == 1 ? 0.0 : (scl_df[i, "EDA_Tonic"] - scl_df[i-1, "EDA_Tonic"]) / 
                       (scl_df[i, "lsl_timestamp"] - scl_df[i-1, "lsl_timestamp"])
        for i in 1:nrow(scl_df)
    ]
    
    # Calculate rolling mean
    window_size = Int(round(eda_sampling_rate))
    rolling_mean = similar(scl_df[!, "EDA_Tonic"], Float64)
    
    for i in 1:nrow(scl_df)
        start_idx = max(1, i - div(window_size, 2))
        end_idx = min(nrow(scl_df), i + div(window_size, 2))
        rolling_mean[i] = mean(scl_df[start_idx:end_idx, "EDA_Tonic"])
    end
    
    # Calculate slope of rolling mean
    slope_rolling_mean = [
        i == 1 ? 0.0 : rolling_mean[i] - rolling_mean[i-1]
        for i in 1:length(rolling_mean)
    ]
    
    # Create plot
    p = plot(eda_df[!, "lsl_timestamp"], slope_rolling_mean, 
             label="SCL Rolling Mean Slope", color=:orange, linewidth=2, 
             title="SCL Slope and Rolling Mean Slope Over Time",
             xlabel="Time (s)", ylabel="Slope", legend=:topright, size=(1000, 300))
    plot!(p, eda_df[!, "lsl_timestamp"], scl_df[!, "EDA_Tonic_Slope"],
          label="Slope of SCL", color=:blue, linewidth=2)
    
    # Save plot
    mkpath("report_images")
    savefig(p, "report_images/$(subject)_eda_slope.png")
    
    return p
end

"""
    eda_report_plot(eda_signals::DataFrame, info::Dict, subject::String)

Generate EDA report plot (requires matplotlib/seaborn via PyCall).
"""
function eda_report_plot(eda_signals::DataFrame, info::Dict, subject::String)
    # Call neurokit2's plotting function
    nk.eda_plot(eda_signals, info)
    
    save_path = "report_images/$(subject)_eda_report.png"
    mkpath("report_images")
    
    # Note: Actual figure saving would be handled by PyCall's matplotlib integration
    println("EDA report would be saved to: $save_path")
    return nothing
end

"""
    eda_qc(filename::String; stim_df::Union{DataFrame, Bool}=false, 
            event::Union{String, Nothing}=nothing, outpath::Union{String, Nothing}=nothing)

Perform quality control on EDA data from XDF file.
"""
function eda_qc(filename::String; stim_df::Union{DataFrame, Bool}=false, 
                event::Union{String, Nothing}=nothing, outpath::Union{String, Nothing}=nothing)
    
    # Extract subject ID
    if contains(filename, "sub-")
        subject = split(split(filename, "sub-")[2], "/")[1]
    else
        subject = "unknown"
    end
    
    # Initialize results dictionary
    vars = Dict(
        "event" => event,
        "sampling_rate" => NaN,
        "signal_integrity_check" => NaN,
        "average_scl" => NaN,
        "scl_sd" => NaN,
        "scl_cv" => NaN,
        "average_scr_amplitude" => NaN,
        "scr_validity" => NaN,
        "snr" => NaN
    )
    
    try
        # Import physiological data
        whole_ps_df = Utils.import_physio_data(filename)
        
        # Get stimulus data if not provided
        if stim_df == false
            stim_df = Utils.import_stim_data(filename)
        end
        
        # Extract event-specific data
        ps_df = Utils.get_event_data(event, whole_ps_df, stim_df)
        
        # Find EDA column
        eda_cols = [col for col in names(ps_df) if contains(uppercase(col), "EDA")]
        
        if isempty(eda_cols)
            error("No EDA column found")
        end
        
        eda_col = eda_cols[1]
        eda_df = select(ps_df, [eda_col, "lsl_timestamp", "time_sec"])
        rename!(eda_df, eda_col => Symbol(eda_col), "time_sec" => :time)
        
        # Calculate sampling rate
        eda_sampling_rate = Utils.get_sampling_rate(eda_df)
        
        # Preprocess EDA
        eda_signals, info = eda_preprocess(eda_df, eda_sampling_rate, eda_col)
        
        # Calculate metrics
        average_scl, scl_sd, scl_cv = scl_stability(vec(Matrix(eda_signals[!, "EDA_Tonic"])))
        average_scr_amplitude, scr_amplitude_validity = scr_amplitudes(info)
        signal_integrity = eda_signal_integrity_check(eda_df, eda_col)
        snr = eda_snr(eda_signals, eda_df, eda_sampling_rate, eda_col)
        
        # Update results
        vars["sampling_rate"] = eda_sampling_rate
        println("Effective sampling rate: $(round(eda_sampling_rate; digits=3)) Hz")
        
        vars["signal_integrity_check"] = signal_integrity
        println("Signal Integrity Check: $(round(signal_integrity; digits=3)) %")
        
        vars["average_scl"] = average_scl
        println("Average Skin Conductance Level: $(round(average_scl; digits=3)) mS")
        
        vars["scl_sd"] = scl_sd
        println("SCL Standard Deviation: $(round(scl_sd; digits=3)) mS")
        
        vars["scl_cv"] = scl_cv
        println("SCL Coefficient of Variation: $(round(scl_cv; digits=3)) %")
        
        vars["average_scr_amplitude"] = average_scr_amplitude
        println("Average SCR Amplitude: $(round(average_scr_amplitude; digits=3)) mS")
        
        vars["scr_validity"] = scr_amplitude_validity
        println("SCR Validity: $(round(scr_amplitude_validity; digits=3)) %")
        
        vars["snr"] = snr
        println("Signal to Noise Ratio: $(round(snr; digits=3)) dB")
        
        # Generate plots
        eda_slope_fig = scl_trend_analysis(eda_signals, eda_df, eda_sampling_rate, subject)
        eda_report_fig = eda_report_plot(eda_signals, info, subject)
        
        # Save data if requested
        if outpath !== nothing
            CSV.write(outpath, eda_df)
        end
        
        return vars, eda_slope_fig, eda_report_fig, whole_ps_df, false
        
    catch e
        @warn "Error processing EDA data for participant $subject in $filename: $e"
        for key in keys(vars)
            if key != "event"
                vars[key] = NaN
            end
        end
        return vars, nothing, nothing, DataFrame(), true
    end
end

end # module EDA_QC
