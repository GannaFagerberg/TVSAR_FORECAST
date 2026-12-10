using JLD2
using Statistics

path = joinpath(homedir(), "Desktop", "origin_0029.jld2")

d = JLD2.load(path)

@show d["model"]
@show d["train_start"]
@show d["train_end"]
@show size(d["theta_post"])
@show size(d["sigma_e_post"])

θₜpost = d["theta_post"]
Hₜpost = d["h_post"]

ϕpost = d["phi_post"]
μpost = d["mu_post"]

ϕ̃post = d["phi_sv_post"]
μ̃post = d["mu_sv_post"]
h̃post = d["h_sv_post"]

σₑ_history = d["sigma_e_post"]

nPosterior = size(θₜpost, 2)

σₑ_wrong = σₑ_history[1:nPosterior]
σₑₜpost  = σₑ_history[end, :]

probs = [0.01, 0.025, 0.05, 0.5, 0.95, 0.975, 0.99]

@show quantile(σₑ_wrong, probs)
@show quantile(σₑₜpost, probs)

@show mean(σₑ_wrong)
@show mean(σₑₜpost)