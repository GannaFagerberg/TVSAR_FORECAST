using HTTP, CSV, DataFrames, Dates

url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=TRFVOLUSM227NFWA"

df = CSV.read(
    IOBuffer(HTTP.get(url).body),
    DataFrame
)

rename!(df, [:DATE, :passengers])

df.DATE = Date.(df.DATE)

# Freeze the dataset for the forecasting experiment
df = df[
    (df.DATE .>= Date(1970, 1, 1)) .&
    (df.DATE .<= Date(2026, 9, 1)),
    :
]

sort!(df, :DATE)

# Validate the data
@assert df.DATE == collect(
    Date(1970, 1, 1):Month(1):Date(2026, 9, 1)
)

@assert nrow(df) == 681
@assert !any(ismissing, df.passengers)
@assert all(x -> isfinite(x) && x > 0, df.passengers)

# Save in the same directory as the electricity data
data_dir = raw"C:\Users\Anna Fagerberg\Desktop\PROJECTS IN JULIA\DATA"

file_path = joinpath(data_dir, "US_vehicle_VMT.csv")

CSV.write(file_path, df)

@show first(df.DATE)
@show last(df.DATE)
@show nrow(df)
@show file_path