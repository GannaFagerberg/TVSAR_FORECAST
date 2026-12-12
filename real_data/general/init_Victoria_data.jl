# Dataset-specific initialization only. No sampler settings in this file.
using CSV, DataFrames, Dates, Statistics

# Edit these settings for the rolling-window experiment.
data_dir = raw"C:\Users\Anna Fagerberg\Desktop\PROJECTS IN JULIA\DATA"
origin = 21
nTrain, H, origin_spacing = 43200, 168, 168
TRAIN_START = DateTime(2015,3,15,8)
FIRST_ORIGIN = DateTime(2020,2,17,8)
sd = 1.0

# Load data and construct the original cluster windows.
df = CSV.read(joinpath(data_dir,"AustralianElecPriceDemand202512_hourly.csv"), DataFrame)
df.datetime = DateTime.(df.datetime)
sort!(df, :datetime)
dates = df.datetime
train_start_idx = findfirst(==(TRAIN_START), dates)
first_origin_idx = findfirst(==(FIRST_ORIGIN), dates)
@assert !isnothing(train_start_idx) && !isnothing(first_origin_idx)
@assert first_origin_idx - train_start_idx == nTrain
@assert origin in 21:72
test_start_idx = first_origin_idx + (origin-1)*origin_spacing
test_end_idx = test_start_idx + H - 1
train_end_idx = test_start_idx - 1
train_start_idx = train_end_idx - nTrain + 1
@assert train_start_idx >= 1 && test_end_idx <= nrow(df)
df_train = df[train_start_idx:train_end_idx,:]
df_test = df[test_start_idx:test_end_idx,:]

y_train = Float64.(df_train.demand_VIC)
y_test_raw = Float64.(df_test.demand_VIC)
data_train = copy(y_train)
time_train = timestamp_train = df_train.datetime
time_test = timestamp_test = df_test.datetime
train_start, train_end = first(time_train), last(time_train)
test_start, test_end = first(time_test), last(time_test)
@assert length(y_train) == nTrain && length(y_test_raw) == H
@assert last(time_train) + Hour(1) == first(time_test)
@assert all(y_train .> 0) && all(y_test_raw .> 0)

# Original transformation, including original centering convention.
logy = log.(y_train)
train_mean = median(logy[1:30])
x_train = logy ./ sd .- train_mean
x = copy(x_train)
y_test_centered = log.(y_test_raw) ./ sd .- train_mean
y_test = copy(y_test_centered)
forecast_horizon = H
@assert all(isapprox.(exp.((x_train .+ train_mean).*sd), y_train))
@assert all(isapprox.(exp.((y_test_centered .+ train_mean).*sd), y_test_raw))
@show origin train_start train_end test_start test_end train_mean
