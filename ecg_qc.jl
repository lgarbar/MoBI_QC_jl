module ECG_QC

using DataFrames
using Statistics
using Printf
using PyCall

include("utils.jl")

# Import Python's neurokit2 and scipy
const nk = PyNULL()
const scipy_stats = PyNULL()
const scipy_signal = PyNULL()

function __init__()
    copy!(nk, pyimport("neurokit2"))
    copy!(scipy_stats, pyimport("scipy.stats"))
    copy!(scipy_signal, pyimport("scipy.signal"))
end

export ecg_qc, ecg_preprocess, average_heartrate, ecg_quality_kurtosis_SQI,
       ecg_quality_psd_SQI, ecg_quality_baseline_power_SQI, ecg_snr, ecg_report_plot

"""
    ecg_preprocess(ecg_df::DataFrame, ecg_sampling_rate::Float64)

Preprocess ECG data using NeuroKit2 (via PyCall).
"""
function ecg_preprocess(ecg_df::DataFrame, ecg_sampling_rate::Float64)
    ecg_signal = vec(Matrix(ecg_df[!, "ECG"]))
    
    # Call neurokit2.ecg_process via PyCall
    result = nk.ecg_process(ecg_signal, sampling_rate=ecg_sampling_rate, method="neurokit")
    
    # result is a tuple: (signals_df, info_dict)
    signals_py = result[1]
    info_py = result[2]
    
    # Convert PyObject DataFrames to Julia DataFrames
    signals = DataFrame(signals_py)
    info = Dict(info_py)
    
    return signals, info
end

"""
    average_heartrate(ecg_signals::DataFrame)

Calculate average heart rate from processed ECG signals.
"""
function average_heartrate(ecg_signals::DataFrame)
    if !hasproperty(ecg_signals, Symbol("ECG_Rate"))
        return NaN
    end
    return mean(skipmissing(ecg_signals[!, "ECG_Rate"]))
end

"""
    ecg_quality_kurtosis_SQI(ecg_cleaned::Vector, method::String="fisher")

Compute kurtosis of cleaned ECG signal for quality assessment.
"""
function ecg_quality_kurtosis_SQI(ecg_cleaned::Vector, method::String="fisher")
    ecg_array = convert(Vector{Float64}, ecg_cleaned)
    
    if method == "fisher"
        kurtosis_val = scipy_stats.kurtosis(ecg_array, fisher=true)
    else
        kurtosis_val = scipy_stats.kurtosis(ecg_array, fisher=false)
    end
    
    return Float64(kurtosis_val)
end

"""
    ecg_quality_psd_SQI(ecg_cleaned::Vector, sampling_rate::Float64; 
                        window=1024, num_spectrum=[5, 15], dem_spectrum=[5, 40])

Compute Power Spectrum Distribution of QRS wave.
"""
function ecg_quality_psd_SQI(ecg_cleaned::Vector, sampling_rate::Float64; 
                             window=1024, num_spectrum=[5, 15], dem_spectrum=[5, 40])
    ecg_array = convert(Vector{Float64}, ecg_cleaned)
    
    # Use scipy's periodogram or Welch method
    result = nk.signal_power(ecg_array, 
                            sampling_rate=sampling_rate,
                            frequency_band=[num_spectrum, dem_spectrum],
                            method="welch",
                            normalize=false,
                            window=window)
    
    # result is a DataFrame with PSD values
    result_df = DataFrame(result)
    
    num_power = result_df[1, 1]
    dem_power = result_df[1, 2]
    
    return Float64(num_power / dem_power)
end

"""
    ecg_quality_baseline_power_SQI(ecg_cleaned::Vector, sampling_rate::Float64;
                                   window=1024, num_spectrum=[0, 1], dem_spectrum=[0, 40])

Compute relative baseline power in ECG signal.
"""
function ecg_quality_baseline_power_SQI(ecg_cleaned::Vector, sampling_rate::Float64;
                                        window=1024, num_spectrum=[0, 1], dem_spectrum=[0, 40])
    ecg_array = convert(Vector{Float64}, ecg_cleaned)
    
    result = nk.signal_power(ecg_array,
                            sampling_rate=sampling_rate,
                            frequency_band=[num_spectrum, dem_spectrum],
                            method="welch",
                            normalize=false,
                            window=window)
    
    result_df = DataFrame(result)
    
    num_power = result_df[1, 1]
    dem_power = result_df[1, 2]
    
    return Float64((1 - num_power) / dem_power)
end

"""
    ecg_snr(ecg_signals::DataFrame, ecg_sampling_rate::Float64)

Calculate Signal-to-Noise Ratio of ECG signal.
"""
function ecg_snr(ecg_signals::DataFrame, ecg_sampling_rate::Float64)
    if !hasproperty(ecg_signals, Symbol("ECG_Raw")) || !hasproperty(ecg_signals, Symbol("ECG_Clean"))
        return NaN
    end
    
    ecg_raw = vec(Matrix(ecg_signals[!, "ECG_Raw"]))
    ecg_clean = vec(Matrix(ecg_signals[!, "ECG_Clean"]))
    
    signal_power = var(ecg_clean)
    
    noise_signal = ecg_raw .- ecg_clean
    noise_power = var(noise_signal)
    
    snr = 10 * log10(signal_power / noise_power)
    
    return Float64(snr)
end

"""
    ecg_report_plot(ecg_signals::DataFrame, info::Dict, subject::String; path::Union{String, Nothing}=nothing)

Generate ECG report plot (requires matplotlib/seaborn via PyCall).
"""
function ecg_report_plot(ecg_signals::DataFrame, info::Dict, subject::String; path::Union{String, Nothing}=nothing)
    # Call neurokit2's plotting function
    nk.ecg_plot(ecg_signals, info)
    
    # For now, just note that plotting would happen via PyCall
    # In a full implementation, this would handle matplotlib figures
    
    if path !== nothing
        save_path = joinpath(path, "$(subject)_ecg_report.png")
    else
        save_path = "report_images/$(subject)_ecg_report.png"
    end
    
    # Note: Actual figure saving would be handled by PyCall's matplotlib integration
    # plt.savefig(save_path)
    
    println("ECG report would be saved to: $save_path")
    return nothing
end

"""
    ecg_qc(filename::String; stim_df::Union{DataFrame, Bool}=false, event::Union{String, Nothing}=nothing, outpath::Union{String, Nothing}=nothing)

Perform quality control on ECG data from XDF file.
"""
function ecg_qc(filename::String; stim_df::Union{DataFrame, Bool}=false, 
                event::Union{String, Nothing}=nothing, outpath::Union{String, Nothing}=nothing)
    
    # Extract subject ID from filename
    if contains(filename, "sub-")
        subject = split(split(filename, "sub-")[2], "/")[1]
    else
        subject = "unknown"
    end
    
    # Initialize results dictionary
    vars = Dict(
        "event" => event,
        "sampling_rate" => NaN,
        "average_heart_rate" => NaN,
        "kurtosis_SQI" => NaN,
        "power_spectrum_distribution_SQI" => NaN,
        "relative_baseline_power_sqi" => NaN,
        "SNR" => NaN
    )
    
    try
        # Import ECG data
        ecg_col, ecg_df = Utils.import_ecg_data(filename)
        
        if ecg_col === nothing
            error("No ECG column found")
        end
        
        # Get stimulus data if not provided
        if stim_df == false
            stim_df = Utils.import_stim_data(filename)
        end
        
        # Extract event-specific data
        ecg_df = Utils.get_event_data(event, ecg_df, stim_df)
        
        # Ensure ECG column is numeric
        ecg_df = select(ecg_df, ["ECG", "lsl_timestamp", "time_sec"])
        rename!(ecg_df, "time_sec" => "time")
        
        # Calculate sampling rate
        ecg_sampling_rate = Utils.get_sampling_rate(ecg_df)
        
        # Preprocess ECG
        ecg_signals, info = ecg_preprocess(ecg_df, ecg_sampling_rate)
        
        # Get cleaned ECG signal
        ecg_cleaned = vec(Matrix(ecg_signals[!, "ECG_Clean"]))
        
        # Update results
        vars["sampling_rate"] = ecg_sampling_rate
        println("Effective sampling rate: $ecg_sampling_rate Hz")
        
        avg_hr = average_heartrate(ecg_signals)
        vars["average_heart_rate"] = avg_hr
        println("Average heart rate: $avg_hr bpm")
        
        kurtosis_sqi = ecg_quality_kurtosis_SQI(ecg_cleaned)
        vars["kurtosis_SQI"] = kurtosis_sqi
        println("Kurtosis signal quality index: $kurtosis_sqi")
        
        psd_sqi = ecg_quality_psd_SQI(ecg_cleaned, ecg_sampling_rate)
        vars["power_spectrum_distribution_SQI"] = psd_sqi
        println("Power spectrum distribution SQI: $psd_sqi")
        
        baseline_sqi = ecg_quality_baseline_power_SQI(ecg_cleaned, ecg_sampling_rate)
        vars["relative_baseline_power_sqi"] = baseline_sqi
        println("Relative baseline power SQI: $baseline_sqi")
        
        snr = ecg_snr(ecg_signals, ecg_sampling_rate)
        vars["SNR"] = snr
        println("Signal to Noise Ratio: $snr dB")
        
        # Generate report plot
        fig = ecg_report_plot(ecg_signals, info, subject)
        
        # Save data if requested
        if outpath !== nothing
            CSV.write(outpath, ecg_df)
        end
        
        return vars, fig, ecg_df, false
        
    catch e
        @warn "Error processing ECG data for participant $subject in $filename: $e"
        # Return NaN values for all metrics
        for key in keys(vars)
            if key != "event"
                vars[key] = NaN
            end
        end
        return vars, nothing, DataFrame(), true
    end
end

end # module ECG_QC
