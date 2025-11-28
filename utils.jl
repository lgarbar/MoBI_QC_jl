module Utils

using DataFrames
using EzXML
using Dates
using Statistics
using Interpolations
using TimeZones

include("XDF.jl")
include("XDF_proc.jl")

export get_stream_names, get_sampling_rate, get_event_data, import_physio_data, 
       import_ecg_data, import_et_data, import_stim_data, import_eeg_data,
       align_and_resample, get_collection_date, get_durations, load_default_event,
       convert_cols_to_num, reformat_events, find_et_stream_name

"""
    load_default_event(xdf_filename::String, config_path::Union{String, Nothing}=nothing)

Load default event from configuration JSON based on filename.
"""
function load_default_event(xdf_filename::String, config_path::Union{String, Nothing}=nothing)
    if config_path === nothing
        config_path = joinpath(@__DIR__, "default_event.json")
    end
    
    if !isfile(config_path)
        return nothing
    end
    
    config = JSON.parsefile(config_path)
    
    for (task, event) in config
        if contains(lowercase(xdf_filename), lowercase(task))
            return event
        end
    end
    return nothing
end

"""
    get_collection_date(xdf_filename::String)

Get file creation date from XDF file.
"""
function get_collection_date(xdf_filename::String)
    stat = stat(xdf_filename)
    # Use modification time since creation time is not reliably available on all systems
    return Dates.unix2datetime(stat.mtime)
end

"""
    get_stream_names(xdf_obj::Dict)

Get mapping of stream names to indices from XDF data.
"""
function get_stream_names(xdf_obj::Dict)
    stream_dict = Dict{String, Int}()
    for (stream_id, stream_info) in xdf_obj
        if haskey(stream_info, "name") && stream_info["name"] !== nothing
            stream_dict[stream_info["name"]] = stream_id
        end
    end
    return stream_dict
end

"""
    get_sampling_rate(df::DataFrame, time_col::String="lsl_timestamp")

Calculate effective sampling rate from timestamps.
"""
function get_sampling_rate(df::DataFrame, time_col::String="lsl_timestamp")
    if nrow(df) < 2
        return 0.0
    end
    time_diffs = diff(df[!, time_col])
    mean_diff = mean(time_diffs)
    return mean_diff > 0 ? 1.0 / mean_diff : 0.0
end

"""
    import_physio_data(filename::String)

Import physiological data (OpenSignals) from XDF file.
"""
function import_physio_data(filename::String)
    if !endswith(filename, ".xdf")
        error("Only XDF files are currently supported. NWB support will be added later.")
    end
    
    xdf_dict = XDF.read_xdf(filename)
    
    # Find OpenSignals stream
    stream_names = get_stream_names(xdf_dict)
    if !haskey(stream_names, "OpenSignals")
        error("No OpenSignals stream found in XDF file")
    end
    
    df = XDF_proc.get_channel_timeseries(xdf_dict, "OpenSignals")
    return df
end

"""
    import_ecg_data(filename::String)

Extract ECG data from physiological data.
"""
function import_ecg_data(filename::String)
    df = import_physio_data(filename)
    
    # Find ECG column
    ecg_cols = [col for col in names(df) if contains(uppercase(col), "ECG")]
    
    if isempty(ecg_cols)
        @warn "Missing ECG data in physio dataset"
        return nothing, nothing
    end
    
    ecg_col = ecg_cols[1]
    df = select(df, [ecg_col, "lsl_timestamp", "time_sec"])
    rename!(df, ecg_col => "ECG")
    
    return "ECG", df
end

"""
    import_eeg_data(filename::String)

Import EEG data from XDF file.
"""
function import_eeg_data(filename::String)
    xdf_dict = XDF.read_xdf(filename)
    
    stream_names = get_stream_names(xdf_dict)
    if !haskey(stream_names, "EEG")
        error("No EEG stream found in XDF file")
    end
    
    df = XDF_proc.get_channel_timeseries(xdf_dict, "EEG")
    return df
end

"""
    import_et_data(filename::String)

Import eye-tracking data from XDF file.
"""
function import_et_data(filename::String)
    xdf_dict = XDF.read_xdf(filename)
    
    stream_names = get_stream_names(xdf_dict)
    
    # Find eye-tracking stream (case-insensitive search for 'eye' or 'tracker')
    et_stream_name = find_et_stream_name(collect(keys(stream_names)))
    
    if et_stream_name === nothing
        error("No eye-tracking stream found")
    end
    
    df = XDF_proc.get_channel_timeseries(xdf_dict, et_stream_name)
    
    # Add pupil columns if they exist
    if hasproperty(df, Symbol("pupil_diam"))
        df[!, "pupil_left"] = [ismissing(x) ? 0.0 : (isa(x, Vector) ? x[1] : x) for x in df[!, "pupil_diam"]]
        df[!, "pupil_right"] = [ismissing(x) ? 0.0 : (isa(x, Vector) ? x[2] : x) for x in df[!, "pupil_diam"]]
    else
        # Create dummy columns if not present
        df[!, "pupil_left"] = fill(0.0, nrow(df))
        df[!, "pupil_right"] = fill(0.0, nrow(df))
    end
    
    # Calculate pupil mean
    df[!, "pupil_mean"] = [max(df[i, "pupil_left"], 0) + max(df[i, "pupil_right"], 0) > 0 ? 
                           mean([df[i, "pupil_left"], df[i, "pupil_right"]]) : 0.0 for i in 1:nrow(df)]
    
    # Smooth pupil data
    if nrow(df) >= 5
        pupil_smooth = similar(df[!, "pupil_mean"], Float64)
        window_size = 5
        for i in 1:nrow(df)
            start_idx = max(1, i - div(window_size, 2))
            end_idx = min(nrow(df), i + div(window_size, 2))
            pupil_smooth[i] = mean(df[start_idx:end_idx, "pupil_mean"])
        end
        df[!, "pupil_smooth"] = pupil_smooth
    else
        df[!, "pupil_smooth"] = copy(df[!, "pupil_mean"])
    end
    
    # Add time column
    df[!, "time"] = df[!, "lsl_timestamp"] .- df[1, "lsl_timestamp"]
    df[!, "diff"] = vcat(0.0, diff(df[!, "lsl_timestamp"]))
    
    return df
end

"""
    import_stim_data(filename::String)

Extract stimulus/event data from XDF file.
"""
function import_stim_data(filename::String)
    xdf_dict = XDF.read_xdf(filename)
    
    stream_names = get_stream_names(xdf_dict)
    if !haskey(stream_names, "StimLabels")
        error("No StimLabels stream found in XDF file")
    end
    
    df = XDF_proc.get_channel_timeseries(xdf_dict, "StimLabels")
    rename!(df, names(df)[2] => "event")  # Rename first data column to 'event'
    
    # Extract task from filename
    if contains(filename, "task-")
        task = split(split(filename, "task-")[2], "_")[1]
    else
        task = ""
    end
    
    # Map events to trigger codes
    events = Dict(
        "Onset_CPT" => 200,
        "Onset_Crash" => 10,
        "Offset_Crash" => 11,
        "Offset_CPT" => 201
    )
    
    df[!, "trigger"] = [get(events, string(event), missing) for event in df[!, "event"]]
    df[!, "time"] = df[!, "lsl_timestamp"] .- df[1, "lsl_timestamp"]
    
    df = reformat_events(df, task)
    
    return df
end

"""
    reformat_events(df::DataFrame, task::String="")

Reformat event labels to standardized format.
"""
function reformat_events(df::DataFrame, task::String="")
    # Standardize event names
    for i in eachrow(df)
        if contains(lowercase(i.event), "onset")
            i.event = replace(i.event, r"^[Oo]nset[\s_]+" => "Onset_")
        end
    end
    
    # Handle task-specific reformatting
    if lowercase(task) == "nasa"
        # NASA-specific event handling
        try
            idx = findfirst(x -> x == "Onset_LeanEnd", df[!, "event"])
            if idx !== nothing
                df = df[setdiff(1:nrow(df), [idx]), :]
            end
        catch
        end
    end
    
    return df
end

"""
    find_et_stream_name(streams::Vector{String})

Find eye-tracking stream name from list of stream names.
"""
function find_et_stream_name(streams::Vector{String})
    for stream in streams
        if contains(lowercase(stream), "eye") || contains(lowercase(stream), "tracker")
            return stream
        end
    end
    return nothing
end

"""
    get_event_data(event::Union{String, Nothing}, df::DataFrame, stim_df::DataFrame)

Extract data corresponding to a specific event from stimulus dataframe.
"""
function get_event_data(event::Union{String, Nothing}, df::DataFrame, stim_df::DataFrame)
    if event === nothing
        return df
    end
    
    onset_key = "Onset_" * event
    offset_key = "Offset_" * event
    
    onset_rows = findall(x -> x == onset_key, stim_df[!, "event"])
    offset_rows = findall(x -> x == offset_key, stim_df[!, "event"])
    
    if isempty(onset_rows) || isempty(offset_rows)
        return DataFrame()
    end
    
    onset_time = stim_df[onset_rows[1], "lsl_timestamp"]
    offset_time = stim_df[offset_rows[1], "lsl_timestamp"]
    
    event_data = filter(row -> row.lsl_timestamp >= onset_time && row.lsl_timestamp <= offset_time, df)
    return event_data
end

"""
    align_and_resample(df1::DataFrame, df2::DataFrame; srate::Float64=30.0, time_col::String="time")

Align and resample two dataframes to common time grid.
"""
function align_and_resample(df1::DataFrame, df2::DataFrame; srate::Float64=30.0, time_col::String="time")
    df1 = copy(df1)
    df2 = copy(df2)
    
    # Ensure numeric time columns
    df1[!, time_col] = convert.(Float64, df1[!, time_col])
    df2[!, time_col] = convert.(Float64, df2[!, time_col])
    
    # Remove NaN times and sort
    df1 = filter(row -> !isnan(row[time_col]), df1)
    df2 = filter(row -> !isnan(row[time_col]), df2)
    
    sort!(df1, time_col)
    sort!(df2, time_col)
    
    # Find overlapping time range
    t0 = max(df1[1, time_col], df2[1, time_col])
    t1 = min(df1[end, time_col], df2[end, time_col])
    
    # Create target time vector at 30 Hz
    target_time = collect(t0:1/srate:t1)
    
    # Resample dataframes
    function resample_numeric(df, new_time)
        result = DataFrame(Symbol(time_col) => new_time)
        
        for col in names(df)
            if col == time_col
                continue
            end
            
            if eltype(df[!, col]) <: Number
                # Linear interpolation for numeric columns
                itp = linear_interpolation(df[!, time_col], df[!, col], extrapolation_bc=Flat())
                result[!, Symbol(col)] = itp.(new_time)
            else
                # Nearest neighbor for non-numeric
                result[!, Symbol(col)] = [df[argmin(abs.(df[!, time_col] .- t)), col] for t in new_time]
            end
        end
        return result
    end
    
    df1_resampled = resample_numeric(df1, target_time)
    df2_resampled = resample_numeric(df2, target_time)
    
    # Merge dataframes
    merged = innerjoin(df1_resampled, df2_resampled, on=Symbol(time_col), 
                       makeunique=true)
    
    return merged
end

"""
    get_durations(xdf_path::String, task::String, stim_df::DataFrame, df_map::Dict, error_map::Dict)

Calculate durations of each data stream for an experiment arm.
"""
function get_durations(xdf_path::String, task::String, stim_df::DataFrame, 
                       df_map::Dict, error_map::Dict)
    
    streams = collect(keys(df_map))
    
    # Find expected duration from stimulus markers
    onset_mask = findfirst(x -> x == "Onset_" * task, stim_df[!, "event"])
    offset_mask = findall(x -> x == "Offset_" * task, stim_df[!, "event"])
    
    if onset_mask === nothing || isempty(offset_mask)
        error("Could not find Onset_$task or Offset_$task in stimulus data")
    end
    
    exp_start = stim_df[onset_mask, "lsl_timestamp"]
    exp_end = stim_df[offset_mask[1], "lsl_timestamp"]
    exp_dur = round(exp_end - exp_start; digits=4)
    
    # Create durations dataframe
    durations_df = DataFrame(
        stream = String[],
        duration = Float64[],
        mm_ss = String[],
        percent = Float64[]
    )
    
    for stream in streams
        # Skip mic in resting state
        if task == "RestingState" && stream == "mic"
            continue
        end
        
        if error_map[stream]
            @warn "No $stream data for participant in $xdf_path"
            continue
        end
        
        event_data = get_event_data(task, df_map[stream], stim_df)
        
        if isempty(event_data)
            push!(durations_df, (stream, 0.0, "00:00:00", 0.0))
            @warn "$stream has no $task data"
            continue
        end
        
        start = event_data[1, "lsl_timestamp"]
        stop = event_data[end, "lsl_timestamp"]
        dur = round(stop - start; digits=4)
        
        # Format as mm:ss
        seconds = Int(round(dur))
        mm_ss_str = string(div(seconds, 60); pad=2) * ":" * string(mod(seconds, 60); pad=2)
        
        percent = round(dur / exp_dur * 100; digits=4)
        
        push!(durations_df, (stream, dur, mm_ss_str, percent))
    end
    
    # Add expected row
    exp_seconds = Int(round(exp_dur))
    exp_mm_ss = string(div(exp_seconds, 60); pad=2) * ":" * string(mod(exp_seconds, 60); pad=2)
    push!(durations_df, ("expected", exp_dur, exp_mm_ss, 100.0))
    
    return durations_df
end

end # module Utils
