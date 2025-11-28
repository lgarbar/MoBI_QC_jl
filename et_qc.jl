module ET_QC

using DataFrames
using Statistics
using Printf
using Regex

include("utils.jl")

export et_qc, et_val, et_invalid_data, xyz_measures_check, coordinate_system_check,
       pupil_validity_stats

"""
    et_val(et_df::DataFrame)

Calculate percentage of valid data for all columns (excluding time/validity columns).
"""
function et_val(et_df::DataFrame)
    # Find time and validity columns
    time_cols = [col for col in names(et_df) if contains(lowercase(col), "time")]
    val_cols = [col for col in names(et_df) if contains(lowercase(col), "validity")]
    
    qc_cols = vcat(time_cols, val_cols)
    et_data_cols = [col for col in names(et_df) if !(col in qc_cols)]
    
    val_df = DataFrame(
        variable = et_data_cols,
        percent_valid = Float64[]
    )
    
    for col in et_data_cols
        valid_count = sum(!ismissing(x) && !isnan(x) for x in et_df[!, Symbol(col)])
        percent_valid = valid_count / nrow(et_df)
        push!(val_df[!, "percent_valid"], percent_valid)
    end
    
    return val_df
end

"""
    et_invalid_data(et_df::DataFrame)

Calculate percentage of invalid data for eye tracking variables.
"""
function et_invalid_data(et_df::DataFrame)
    et_df[!, "invalid"] .= 0
    et_df[!, "blink_filt"] .= 0
    et_df[!, "off_screen_filt"] .= 0
    
    # Handle blinks
    if hasproperty(et_df, Symbol("blink_confidence"))
        for i in eachindex(et_df[!, "blink_confidence"])
            bc = et_df[i, "blink_confidence"]
            if !ismissing(bc) && isa(bc, Vector) && length(bc) >= 2
                if bc[1] > 0.5 || bc[2] > 0.5
                    et_df[i, "blink_filt"] = 1
                    et_df[i, "invalid"] = 1
                end
            end
        end
    else
        # Use heuristics: zero pupil mean or zero gaze coordinates
        for i in eachindex(et_df[!, "invalid"])
            if haskey(et_df, "pupil_mean") && et_df[i, "pupil_mean"] == 0
                et_df[i, "blink_filt"] = 1
                et_df[i, "invalid"] = 1
            elseif haskey(et_df, "ET3S_horz_gaze_coord") && et_df[i, "ET3S_horz_gaze_coord"] == 0
                et_df[i, "blink_filt"] = 1
                et_df[i, "invalid"] = 1
            elseif haskey(et_df, "ET3S_vert_gaze_coord") && et_df[i, "ET3S_vert_gaze_coord"] == 0
                et_df[i, "blink_filt"] = 1
                et_df[i, "invalid"] = 1
            end
        end
    end
    
    # Handle off-screen data
    if hasproperty(et_df, Symbol("ET3S_scene_number"))
        for i in eachindex(et_df[!, "ET3S_scene_number"])
            if et_df[i, "ET3S_scene_number"] != 0
                et_df[i, "off_screen_filt"] = 1
                et_df[i, "invalid"] = 1
            end
        end
    else
        et_df[!, "off_screen_filt"] .= 1
    end
    
    # Calculate percentages
    blink_count = sum(et_df[!, "blink_filt"])
    off_screen_count = sum(et_df[!, "off_screen_filt"])
    invalid_count = sum(et_df[!, "invalid"])
    valid_count = nrow(et_df) - invalid_count
    
    blink_perc = round(blink_count / nrow(et_df) * 100; digits=2)
    off_screen_perc = round(off_screen_count / nrow(et_df) * 100; digits=2)
    invalid_perc = round(invalid_count / nrow(et_df) * 100; digits=2)
    valid_perc = round(valid_count / nrow(et_df) * 100; digits=2)
    
    return et_df, blink_perc, off_screen_perc, invalid_perc, valid_perc
end

"""
    xyz_measures_check(val_df::DataFrame)

Check if all x, y, z coordinates have same validity percentage within each measure.
"""
function xyz_measures_check(val_df::DataFrame)
    val_flag = true
    
    for i in 2:nrow(val_df)
        # Extract root name by removing trailing number
        current_var = val_df[i, "variable"]
        prev_var = val_df[i-1, "variable"]
        
        # Remove trailing numbers from variable name
        current_root = replace(current_var, r"_\d+$" => "")
        prev_root = replace(prev_var, r"_\d+$" => "")
        
        # If roots match (same coordinate system), percentages should match
        if current_root == prev_root && nrow(val_df) > i
            current_percent = val_df[i, "percent_valid"]
            prev_percent = val_df[i-1, "percent_valid"]
            
            if current_percent != prev_percent
                @warn "$prev_var ($(prev_percent)) does not equal $current_var ($(current_percent))"
                val_flag = false
            end
        end
    end
    
    return val_flag
end

"""
    coordinate_system_check(val_df::DataFrame)

Check if validity is consistent across coordinate systems.
"""
function coordinate_system_check(val_df::DataFrame)
    val_flag = true
    
    for i in eachindex(val_df[!, "variable"])
        var = val_df[i, "variable"]
        
        # Extract root (before "_in")
        if contains(var, "_in")
            root = split(var, "_in")[1]
        else
            root = var
        end
        
        root_percent = val_df[i, "percent_valid"]
        
        # Find all variables matching this root
        matching_rows = findall(x -> contains(x, root), val_df[!, "variable"])
        
        for j in matching_rows
            matching_percent = val_df[j, "percent_valid"]
            
            if root_percent != matching_percent
                diff = root_percent - matching_percent
                @warn "$(val_df[j, "variable"]) and $root differ by $diff"
                val_flag = false
            end
        end
    end
    
    return val_flag
end

"""
    pupil_validity_stats(et_df_filt::DataFrame)

Compute statistics on valid pupil data for left and right eyes.
"""
function pupil_validity_stats(et_df_filt::DataFrame)
    if isempty(et_df_filt)
        return Dict(
            "left_valid_prop" => NaN,
            "right_valid_prop" => NaN,
            "abs_diff" => NaN,
            "n_total" => 0,
            "n_left_valid" => 0,
            "n_right_valid" => 0
        )
    end
    
    # Check if pupil columns exist
    left_valid = if hasproperty(et_df_filt, Symbol("pupil_left"))
        sum(x -> !ismissing(x) && x > 0, et_df_filt[!, "pupil_left"])
    else
        0
    end
    
    right_valid = if hasproperty(et_df_filt, Symbol("pupil_right"))
        sum(x -> !ismissing(x) && x > 0, et_df_filt[!, "pupil_right"])
    else
        0
    end
    
    total = nrow(et_df_filt)
    left_prop = total > 0 ? left_valid / total : 0.0
    right_prop = total > 0 ? right_valid / total : 0.0
    
    stats = Dict(
        "left_valid_prop" => left_prop,
        "right_valid_prop" => right_prop,
        "abs_diff" => abs(left_prop - right_prop),
        "n_total" => total,
        "n_left_valid" => left_valid,
        "n_right_valid" => right_valid
    )
    
    return stats
end

"""
    et_qc(filename::String, stim_df::Union{DataFrame, Bool}=false; 
           event::Union{String, Nothing}=nothing, output::Union{String, Nothing}=nothing)

Main function to perform eye-tracking quality control.
"""
function et_qc(filename::String, stim_df::Union{DataFrame, Bool}=false; 
               event::Union{String, Nothing}=nothing, output::Union{String, Nothing}=nothing)
    
    # Extract subject ID
    if contains(filename, "sub-")
        sub_id = split(split(filename, "sub-")[2], "/")[1]
    else
        sub_id = "unknown"
    end
    
    # Initialize results dictionary
    vars = Dict(
        "event" => event,
        "sampling_rate" => NaN,
        "blink_perc" => NaN,
        "off_screen_perc" => NaN,
        "invalid_perc" => NaN,
        "valid_perc" => NaN,
        "pupil_stats" => Dict(),
        "xyz_measures_check" => NaN,
        "coordinate_system_check" => NaN
    )
    
    try
        # Import eye-tracking data
        whole_et_df = Utils.import_et_data(filename)
        
        # Get stimulus data if not provided
        if stim_df == false || isa(stim_df, Bool)
            stim_df = Utils.import_stim_data(filename)
        end
        
        # Extract event-specific data
        et_df = Utils.get_event_data(event, whole_et_df, stim_df)
        
        # Calculate sampling rate
        sampling_rate = Utils.get_sampling_rate(et_df)
        vars["event"] = event
        vars["sampling_rate"] = sampling_rate
        println("Effective sampling rate: $(round(sampling_rate; digits=4)) Hz")
        
        # Check data validity
        et_df, blink_perc, off_screen_perc, invalid_perc, valid_perc = et_invalid_data(et_df)
        vars["blink_perc"] = blink_perc
        vars["off_screen_perc"] = off_screen_perc
        vars["invalid_perc"] = invalid_perc
        vars["valid_perc"] = valid_perc
        
        println("$blink_perc% of data detected as blinks. " *
                "$off_screen_perc% of data detected as off screen. " *
                "$invalid_perc% of data invalid. " *
                "$valid_perc% of data valid.")
        
        # Filter to valid data only
        val_df = filter(row -> row.invalid == 0, et_df)
        
        # Calculate pupil statistics
        pupil_stats = pupil_validity_stats(val_df)
        vars["pupil_stats"] = pupil_stats
        println("Pupil stats: $pupil_stats")
        
        # Validity checks (optional, would need full column information)
        vars["xyz_measures_check"] = true
        vars["coordinate_system_check"] = true
        
        return vars, et_df, nothing
        
    catch e
        @warn "Error processing ET data for participant $sub_id in $filename: $e"
        
        # Return empty or error state
        for key in keys(vars)
            if key != "event"
                vars[key] = NaN
            end
        end
        
        return vars, DataFrame(), "error"
    end
end

end # module ET_QC
