# Peng Jingyu 2025/12/24
# Peking University 2101110617@pku.edu.cn



include("utils.jl")

###############################################################
# 1. single particle trajectory in wave spectrum field
###############################################################
using Plots
Nk=10
rule = waveSpec10_rule
ω1 = 0.05
tanα =10.
bw2 = 0.15
bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz

r=1;
theta = π
phi = 0
ϕ = 0
Ttr = 0.
Δt = 2pi/250
T = 2pi*500+Δt # Total time
ψ0ks = zeros(Nk) # 初相位
ϕks = ϕ.+ψ0ks # 初相位加上ψ0ks

u0 = [ϕks..., r*sin(theta)*cos(phi),
       r*sin(theta)*sin(phi), r*cos(theta)] # ψ x y z
ds_spec = CoupledODEs(rule, u0, p0; diffeq)

step!(ds_spec, 0, true) # 先走一段时间，避免暂态过程影响
X_traj, t = trajectory(ds_spec, T; Δt = Δt);
X = Matrix(X_traj) # Convert to matrix for easier manipulation

ψs = X[:,1:Nk]
# rcs = [flcr_wave(ψs[ψi,:], p0) for ψi in eachindex(t)]
Bws = [b_wave(ψs[ψi,:], p0) for ψi in eachindex(t)]
Bs = [b + [0., 0., 1.] for b in Bws]
# bNorms = norm.(Bs)
peffs = [peff(ψs[ψi,:], p0) for ψi in eachindex(t)]

# gyro period开始的时间
gyro_period_n = Int(round(2pi / Δt ))
gyro_period_start = 1:gyro_period_n:(length(t)-gyro_period_n)
gyro_period_center = gyro_period_start .+ (gyro_period_n÷2)
tGyro = t[gyro_period_start] .+ pi # 计算每个gyro period的中心时间

gyro_period_num = length(gyro_period_start)
μGyro = zeros(gyro_period_num) # 存储每个gyro period的平均磁矩
vzGyro = zeros(gyro_period_num) # 存储每个gyro period的平均vz
bGyro = zeros(gyro_period_num, 3) # 存储每个gyro period的平均磁场
bGyroNorm = zeros(gyro_period_num) # 存储每个gyro period的平均磁场模
vpGyro = zeros(gyro_period_num) # 存储每个gyro period的平均平行速度
# Rc = zeros(gyro_period_num) # 存储每个gyro period的曲率半径
Peff = zeros(gyro_period_num) # 存储每个gyro period的有效曲率半径

Threads.@threads for i in 1:gyro_period_num
    start = gyro_period_start[i]
    end_ = min(start + gyro_period_n - 1, length(t))
    thebGyro = mean(Bs[start:end_])
    bGyro[i, :] = thebGyro
    bGyroNorm[i] = norm(thebGyro)
    for j in 1:gyro_period_n
        v_parallel = dot(vec(X[start+j-1, (Nk+1):(Nk+3)]), thebGyro) / bGyroNorm[i]
        v_perp = sqrt(1 - v_parallel^2)
        # ρ = v_perp / bGyroNorm[i]
        # lb = lb_wave(vec(X[start+j-1, 1:Nk]), p0)
        # lb_perp = deepcopy(lb)
        # lb_perp[:,3] .= 0. # 计算垂直方向的∇B
        # Peff[i] += rcs[start+j-1]*norm(lb)/norm(lb_perp)/ρ / gyro_period_n
        μGyro[i] += 0.5 * v_perp^2 / bGyroNorm[i] / gyro_period_n
        vpGyro[i] += v_parallel / gyro_period_n
        Peff[i] += peffs[start+j-1] /v_perp/ gyro_period_n
    end
    vzGyro[i] = mean(X[start:end_, Nk+3]) # 计算每个gyro period的平均vz`
    # Rc[i] = mean(rcs[start:end_])
end

# vperpGyro = sqrt.(1 .- vpGyro.^2) # 计算每个gyro period的平均垂直速度
# ρ = vperpGyro ./ bGyroNorm # 计算每个gyro period的回旋半径

# 算一下拉雅普诺夫指数
λ = lyapunov(ds_spec, 10000; Ttr = 100, u0 = u0)
λ = round(λ, digits=3)

# 计算一下local growth rates LGR, 计算一个回旋周期内的增长率
λlocal = local_growth_rates(ds_spec, X_traj[gyro_period_center]; Δt = 2pi)
λmeans = mean(λlocal; dims = 2)

bw2_3 = round(bw2, digits=3)
p1 = plot(
    tGyro, μGyro,
    ylabel = L"\mu_{m}^*",
    title = L"N="*"$Nk, "*L"B_w^2/B_0^2="*"$(bw2_3), "*L"\omega_1/\Omega_i="*"$ω1, "*L"\tan\alpha="*"$tanα",
    color = :black,
    framestyle = :box,
    grid = false,
    legend = false,
    # dpi = 1200,
    xlims = (0, t[end]),
    ylims = (0., 1.),
    annotation = ((0.02, 0.98), text(figIds[1], 12, :top, :left), :black)
)
# quiver!(p1, [505], [0.37], quiver=([0], [-0.15]), color=:black, linewidth=2)
# quiver!(p1, [660], [0.37], quiver=([0], [-0.15]), color=:black, linewidth=2)
p2 = plot(
    tGyro, vpGyro,
    # xlabel = "Time",
    ylabel = L"v_{\parallel}/v_A",
    color = :black,
    framestyle = :box,
    grid = false,
    label = :none,
    legend = :topright,
    # dpi = 1200,
    xlims = (0, t[end]),
    ylims = (-1, 1.),
    annotate = ((0.02, 0.98), text(figIds[3], 12, :top, :left), :black),
)
plot!(
    p2,
    [0, t[end]],
    [0., 0.],
    color = :black,
    linewidth = 1.5,
    linestyle = :dash,
    label = L"v_{\parallel}=0",
)

p3 = plot(
    tGyro, bGyroNorm,
    # xlabel = "Time",
    ylabel = L"|B|/B_0",
    color = :black,
    framestyle = :box,
    grid = false,
    label = :none,
    legend = false,
    # dpi = 1200,
    xlims = (0, t[end]),
    annotate = ((0.02, 0.98), text(figIds[2], 12, :top, :left), :black),
)
quiver!(p3,[200,],[1.5,],quiver=([700,],[0,]),arrow=arrow(:open, :both),linewidth=5,color=:red)
annotate!(p3,550,1.8,text("mirror-like field", 8, :middle, :middle, :red),)
p4 = plot(
    tGyro, Peff,
    xlabel = "t "*L"~[1/\Omega_i]",
    # ylabel = L"P_{eff.}=R_c||\nabla B||_{F}/\rho_i||\nabla_{\perp} B||_{F}",
    ylabel = L"P_{eff.}",
    color = :black,
    framestyle = :semi,
    grid = false,
    label = :none,
    legend = :topright,
    # dpi = 1200,
    xlims = (0, t[end]),
    annotate = ((0.02, 0.98), text(figIds[4], 12, :top, :left), :black),
    yscale = :log10,
)
plot!(
    p4,
    [0, t[end]],
    [25, 25],
    color = :black,
    linewidth = 1.5,
    linestyle = :dash,
    label = L"P_{eff.}=25",
)
p4_2 = twinx()
plot!(p4_2, tGyro, λmeans,
    color = :green,
    linewidth = 1.,
    ylabel = L"\lambda_{local}",
    legend = false,
    yguidefontcolor=:green,
    framestyle = :semi,
    grid = false,
    foreground_color_axis = :green,
    foreground_color_border = :green,
    foreground_color_text = :green,
    xlims = (0, t[end]),
    # ylims = (0.12,0.3),
)

plot(p1, p3, p2, p4,
    layout = (4, 1),
    dpi = 1200,
    size = (800, 800),
)
figname = "figure/particleTrajectory_Nk$(Nk)_bw2_$(bw2_3)_ω1_$(ω1)_tanα$(tanα).png"
savefig(figname)


#############################################################
# 2.a \Delta mu vs Peff scatter plot
##############################################################
using Plots
using Plots.PlotMeasures
Nk=10
rule = waveSpec10_rule
ω1 = 0.05
tanα =10.
bw2 = 0.15
bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz

r=1;
theta = range(0., pi, length=5); # Initial phase
phi = 0
Nϕ = 10
ϕ = range(0., 2*pi, length=Nϕ); # Initial phase
Δt = 2pi/250
T = 2pi*500+Δt # Total time
Ttr = 0.
ψ0ks = zeros(Nk) # 初相位
ϕks = [ϕ[i].+ψ0ks for i in 1:Nϕ] # 初相位加上ψ0ks

u0s = [[ϕk..., r*sin(thetai)*cos(phi),
      r*sin(thetai)*sin(phi), 
      r*cos(thetai)] # ψ x y z
      for ϕk in ϕks for thetai in theta] # ψ x y z

bw2_3 = round(bw2, digits=3)
thetitle = L"N="*"$Nk, "*L"B_w^2/B_0^2="*"$(bw2_3), "*L"\omega_1/\Omega_i="*"$ω1, "*L"\tan\alpha="*"$tanα" 
p = plot(
    [25, 25],
    [0, 0.25],
    color = :black,
    linewidth = 1.5,
    linestyle = :dash,
    legend = :topright,
    label = L"P_{eff.}=25",
    xlabel = L"P_{eff.}",
    ylabel = L"\Delta\mu_{m}^*",
    # title = thetitle,
    framestyle = :box,
    # grid = false,
    dpi = 1200,
    xscale = :log10,
    xlims = (3, 400),
    ylims = (0, 0.2),
    size = (400, 300),
    bottom_margin = 5mm,
)

for u_i in eachindex(u0s)
u0 = u0s[u_i]    
ds_spec = CoupledODEs(rule, u0, p0; diffeq)
step!(ds_spec, Ttr, true) # 先走一段时间，避免暂态过程影响
X_traj, t = trajectory(ds_spec, T; Δt = Δt);
X = Matrix(X_traj) # Convert to matrix for easier manipulation

ψs = X[:,1:Nk]
rcs = [flcr_wave(ψs[ψi,:], p0) for ψi in eachindex(t)]
Bws = [b_wave(ψs[ψi,:], p0) for ψi in eachindex(t)]
Bs = [b + [0., 0., 1.] for b in Bws]
# bNorms = norm.(Bs)

# gyro period开始的时间
gyro_period_n = Int(round(2pi / Δt ))
gyro_period_start = 1:gyro_period_n:(length(t)-gyro_period_n)
gyro_period_center = gyro_period_start .+ (gyro_period_n÷2)
tGyro = t[gyro_period_start] .+ pi # 计算每个gyro period的中心时间

gyro_period_num = length(gyro_period_start)
μGyro = zeros(gyro_period_num) # 存储每个gyro period的平均磁矩
# vzGyro = zeros(gyro_period_num) # 存储每个gyro period的平均vz
bGyro = zeros(gyro_period_num, 3) # 存储每个gyro period的平均磁场
bGyroNorm = zeros(gyro_period_num) # 存储每个gyro period的平均磁场模
# vpGyro = zeros(gyro_period_num) # 存储每个gyro period的平均平行速度
# Rc = zeros(gyro_period_num) # 存储每个gyro period的曲率半径
Peff = zeros(gyro_period_num) # 存储每个gyro period的有效曲率半径

Threads.@threads for i in 1:gyro_period_num
    start = gyro_period_start[i]
    end_ = min(start + gyro_period_n - 1, length(t))
    thebGyro = mean(Bs[start:end_])
    bGyro[i, :] = thebGyro
    bGyroNorm[i] = norm(thebGyro)
    for j in 1:gyro_period_n
        v_parallel = dot(vec(X[start+j-1, (Nk+1):(Nk+3)]), thebGyro) / bGyroNorm[i]
        v_perp = sqrt(1 - v_parallel^2)
        ρ = v_perp / bGyroNorm[i]
        lb = lb_wave(vec(X[start+j-1, 1:Nk]), p0)
        lb_perp = deepcopy(lb)
        lb_perp[:,3] .= 0. # 计算垂直方向的∇B
        Peff[i] += rcs[start+j-1]*norm(lb)/norm(lb_perp)/ρ / gyro_period_n
        μGyro[i] += 0.5 * v_perp^2 / bGyroNorm[i] / gyro_period_n
        # vpGyro[i] += v_parallel / gyro_period_n
    end
    # vzGyro[i] = mean(X[start:end_, Nk+3]) # 计算每个gyro period的平均vz`
    # Rc[i] = mean(rcs[start:end_])
end

ΔμGyro = 0.5*(abs.(μGyro[3:end].- μGyro[2:end-1]) .+ abs.(μGyro[1:end-2].- μGyro[2:end-1])) # 计算磁矩的变化
# ΔμGyro = abs.(μGyro[3:end].- μGyro[1:end-2])
scatter!(p,
    Peff[2:end-1],
    # Reff[2:end-1],
    ΔμGyro,
    markersize = 0.5,
    markerstrokewidth = 0,
    markerstrokestyle = :none,
    label=:none,
)
# 从0-100分成100份，计算每个区间内的平均值

# bin_means = zeros(length(bin_centers))
# # bin_counts = zeros(length(bin_centers))
# # bin_middles = zeros(length(bin_centers))
# bin_stds = zeros(length(bin_centers))
# for i in 1:20
#     bin_indices = findall((bins[i] .<= Reff[2:end-1]) .& (Reff[2:end-1] .< bins[i+1]))
#     # bin_indices = findall((bins[i] .<= Reff[2:end-1]./bw) .& (Reff[2:end-1]./bw .< bins[i+1]))
#     bin_means[i] = mean(ΔμGyro[bin_indices])
#     # bin_counts[i] = length(bin_indices)
#     if !isempty(bin_indices)
#         # bin_middles[i] = middle(ΔμGyro[bin_indices])
#         bin_stds[i] = std(ΔμGyro[bin_indices],mean=bin_means[i])
#     else
#         bin_stds[i] = NaN
#         # bin_middles[i] = NaN
#     end
# end
# ΔμGyro_means[:,u_i] = bin_means
# ΔμGyro_stds[:,u_i] = bin_stds
@info "Finished u0 $u_i "
end

figname = "figure/muChange_Nk$(Nk)_bw2$(bw2_3)_ω1$(ω1)_tanα$(tanα).png"
savefig(p, figname)

#############################################################
# 2.b magnetic field line and particle trajectory 3D plot
##############################################################
function waveSpec10_rule_with_xyz(u,p,t)
    Nk = 10 
    bx = 0.
    by = 0.
    bz = 1.
    for i in 1:Nk
        αk = atan(p[Nk+i], p[2*Nk+i]) # αk = atan(kx, kz)
        bx += -p[i] * cos(αk) * sin(u[i])
        by += p[i] * cos(u[i])
        bz += p[i] * sin(αk) * sin(u[i])
    end
    du1 = p[Nk+1]*u[Nk+1] + p[2Nk+1]*u[Nk+3]
    du2 = p[Nk+2]*u[Nk+1] + p[2Nk+2]*u[Nk+3]
    du3 = p[Nk+3]*u[Nk+1] + p[2Nk+3]*u[Nk+3]
    du4 = p[Nk+4]*u[Nk+1] + p[2Nk+4]*u[Nk+3]
    du5 = p[Nk+5]*u[Nk+1] + p[2Nk+5]*u[Nk+3]
    du6 = p[Nk+6]*u[Nk+1] + p[2Nk+6]*u[Nk+3]
    du7 = p[Nk+7]*u[Nk+1] + p[2Nk+7]*u[Nk+3]
    du8 = p[Nk+8]*u[Nk+1] + p[2Nk+8]*u[Nk+3]
    du9 = p[Nk+9]*u[Nk+1] + p[2Nk+9]*u[Nk+3]
    du10 = p[Nk+10]*u[Nk+1] + p[2Nk+10]*u[Nk+3]
    du11 = u[Nk+2]*bz - u[Nk+3]*by
    du12 = u[Nk+3]*bx - u[Nk+1]*bz
    du13 = u[Nk+1]*by - u[Nk+2]*bx
    du14 = u[Nk+1] #x
    du15 = u[Nk+2] #y
    du16 = u[Nk+3] #z
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12, du13, du14, du15, du16)
end

function B10_fieldLine_rule(u,p,t)
    Nk = 10 
    bx = 0.
    by = 0.
    bz = 1.
    for i in 1:Nk
        ψ = p[Nk+i]*u[1] + p[2*Nk+i]*u[3]
        αk = atan(p[Nk+i], p[2*Nk+i]) # αk = atan(kx, kz)
        bx += -p[i] * cos(αk) * sin(ψ)
        by += p[i] * cos(ψ)
        bz += p[i] * sin(αk) * sin(ψ)
    end
    du1 = bx
    du2 = by
    du3 = bz
    return SVector(du1, du2, du3)
end

function B10_fieldLine_rule_inv(u,p,t)
    Nk = 10 
    bx = 0.
    by = 0.
    bz = 1.
    for i in 1:Nk
        ψ = p[Nk+i]*u[1] + p[2*Nk+i]*u[3]
        αk = atan(p[Nk+i], p[2*Nk+i]) # αk = atan(kx, kz)
        bx += -p[i] * cos(αk) * sin(ψ)
        by += p[i] * cos(ψ)
        bz += p[i] * sin(αk) * sin(ψ)
    end
    du1 = bx
    du2 = by
    du3 = bz
    return SVector(-du1, -du2, -du3)
end

Nk=10
rule = waveSpec10_rule_with_xyz
ω1 = 0.05
tanα =10.
bw2 = 0.15
bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz

r=1;
theta = π
phi = 0
ϕ = 0
Ttr = 0.
Δt = 2pi/250
T = 2pi*250+Δt # Total time
ψ0ks = zeros(Nk) # 初相位
ϕks = ϕ.+ψ0ks # 初相位加上ψ0ks

u0 = [ϕks..., r*sin(theta)*cos(phi),
       r*sin(theta)*sin(phi), r*cos(theta),
       0.,0.,0.] # ψ x y z
ds_spec = CoupledODEs(rule, u0, p0; diffeq)

step!(ds_spec, 0, true) # 先走一段时间，避免暂态过程影响
X_traj, t = trajectory(ds_spec, T; Δt = Δt);
X = Matrix(X_traj) # Convert to matrix for easier manipulation

ψs = X[:,1:Nk]
# rcs = [flcr_wave(ψs[ψi,:], p0) for ψi in eachindex(t)]
Bws = [b_wave(ψs[ψi,:], p0) for ψi in eachindex(t)]
Bs = [b + [0., 0., 1.] for b in Bws]
B_norm = norm.(Bs)

v_parallel = vec( sum(X[:, Nk+1:Nk+3] .* reduce(hcat, Bs)', dims=2) ./ B_norm ) # 计算平行速度
μGyro = 0.5 * (1 .- v_parallel.^2) ./ B_norm # 计算磁矩
gyro_period_n = Int(round(2pi / Δt ))
gyro_period_start = 1:gyro_period_n:(length(t)-gyro_period_n)
tGyro = t[gyro_period_start] .+ pi # 计算每个gyro period的中心时间
gyro_period_num = length(gyro_period_start)

μx = zeros(gyro_period_num) # 存储回旋周期的x坐标
μy = zeros(gyro_period_num) # 存储回旋周期的y坐标
μz = zeros(gyro_period_num) # 存储回旋周期的z坐
Threads.@threads for i in 1:gyro_period_num
    start = gyro_period_start[i]
    end_ = min(start + gyro_period_n - 1, length(t))
    for j in 1:gyro_period_n
        μx[i] += X[start+j-1, Nk+4] / gyro_period_n
        μy[i] += X[start+j-1, Nk+5] / gyro_period_n
        μz[i] += X[start+j-1, Nk+6] / gyro_period_n
    end
end
bw2_3 = round(bw2, digits=3)

using GLMakie
GLMakie.activate!()
the_title = L"N="*"$Nk, "*L"B_w^2/B_0^2="*"$(bw2_3), "*L"\omega_1/\Omega_i="*"$ω1, "*L"tan\alpha="*"$tanα"
cs = [:red,:blue,:red,:red]
fig = Figure(; size=(600, 600))
ax1 = Axis3(fig[1, 1]; 
xlabel = L"x\Omega_i/v_A", ylabel = L"y\Omega_i/v_A",
zlabel = L"z\Omega_i/v_A",
xlabelfont = :bold, ylabelfont = :bold, zlabelfont = :bold,
xlabelsize=20,ylabelsize=20,zlabelsize=20,
aspect = (1,1,1),
# title = the_title,
titlesize = 20,
# perspectiveness=.2,
# elevation = 0.05π,
# azimuth = 0.05π,
# protrusions = 50
)
# set_ambient_light!(ax1.scene, :white)

zlims!(ax1, -20, 760) # 0.5_1
xlims!(ax1, -5, 5)
ylims!(ax1, -35, 10)

GLMakie.lines!(ax1, 
    X[:,Nk+4], X[:,Nk+5], X[:,Nk+6],
    color = :black,
)

u0s = [
    [μx[i], μy[i], μz[i]] for i in [2,120]
] # 初始条件，ψ=0, x, y=0, z
# push!(u0s, [X4[12000,5], X4[12000,6], X4[12000,7]])
cpawFieldLine = CoupledODEs(B10_fieldLine_rule, u0s[1], p0)
systems = [deepcopy(cpawFieldLine) for _ in 1:Threads.nthreads()-1]
pushfirst!(systems, cpawFieldLine)
T = 1000
Δt = 0.025
N_steps = Int(T/Δt)+1
N_initial_conditions = length(u0s)
bxs = zeros(N_steps, length(u0s)) # 存储x方向的磁场
bys = zeros(N_steps, length(u0s)) # 存储y方向的磁场
bzs = zeros(N_steps, length(u0s)) # 存储z方向的磁场
Threads.@threads for i in eachindex(u0s)
    system = systems[Threads.threadid()]
    local X, _ = trajectory(system, T, u0s[i]; Δt = Δt)
    local X = Matrix(X) # Convert to matrix for easier manipulation
    bxs[:, i] = X[:, 1] # 取出x方向的磁场
    bys[:, i] = X[:, 2] # 取出y方向的磁场
    bzs[:, i] = X[:, 3] # 取出z方向的
end
for i in 1:length(u0s)
    GLMakie.lines!(ax1, 
        bxs[:, i], 
        bys[:, i], 
        bzs[:, i],
        color = cs[i],
        alpha=1.,
    )
end

u0s = [
    [μx[i], μy[i], μz[i]] for i in [2,120]
] # 初始条件，ψ=0, x, y=0, z
# push!(u0s, [X4[12000,5], X4[12000,6], X4[12000,7]])
cpawFieldLine = CoupledODEs(B10_fieldLine_rule_inv, u0s[1], p0)
systems = [deepcopy(cpawFieldLine) for _ in 1:Threads.nthreads()-1]
pushfirst!(systems, cpawFieldLine)
T = 1000
Δt = 0.025
N_steps = Int(T/Δt)+1
N_initial_conditions = length(u0s)
bxs = zeros(N_steps, length(u0s)) # 存储x方向的磁场
bys = zeros(N_steps, length(u0s)) # 存储y方向的磁场
bzs = zeros(N_steps, length(u0s)) # 存储z方向的磁场
Threads.@threads for i in eachindex(u0s)
    system = systems[Threads.threadid()]
    local X, _ = trajectory(system, T, u0s[i]; Δt = Δt)
    local X = Matrix(X) # Convert to matrix for easier manipulation
    bxs[:, i] = X[:, 1] # 取出x方向的磁场
    bys[:, i] = X[:, 2] # 取出y方向的磁场
    bzs[:, i] = X[:, 3] # 取出z方向的
end
for i in 1:length(u0s)
    GLMakie.lines!(ax1, 
        bxs[:, i], 
        bys[:, i], 
        bzs[:, i],
        color = cs[i],
        alpha=1.,
    )
end
scatter!(ax1, X[1,Nk+4], X[1,Nk+5], X[1,Nk+6], color = :green, markersize=20)
fig

inch = 96
save("figure/magFieldLineSwitch_Nk$(Nk)_bw2_$(bw2_3)_ω1_$(ω1)_tanα$(tanα).png",
    fig,px_per_unit = 300/inch)


##############################################################
# 3. search Peff minimum in parameter space using optimization
##############################################################
########################## N ##########################
using Optim
using Plots
# Nk=21
# ω1 = 0.25
tanα =5.
Nks = 1:30
bw2 = 0.05; # 波动磁场的振幅平方
ω1 = 0.05; # 频率范围
inner_optimizer = GradientDescent()

Peff_mins = zeros(length(Nks))
Threads.@threads for Nk_i in eachindex(Nks)
    Nk = Nks[Nk_i]
    lower = zeros(Nk)
    upper = 2pi*ones(Nk)
    initial_x = pi*ones(Nk)
    # 计算波谱
    local bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
    local p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz
    # f(ψ) = peff(ψ, p0)
    local optimize_result = optimize(x->peff(x,p0), lower, upper, initial_x, Fminbox(inner_optimizer))
    Peff_mins[Nk_i] = Optim.minimum(optimize_result)
    # @info("Finished Nk=$Nk")
end

figid = 1
the_title = L"B_w^2/B_0^2="*"$(bw2), "*L"\omega_1/\Omega_i="*"$(ω1), "*L"\tan\alpha="*"$(tanα)"
p1 = plot(Nks, Peff_mins, xlabel = "N", ylabel = L"P_{eff.}^{m}", title = the_title, 
     xlims = (1, maximum(Nks)), ylims = (0, 45), 
    legend = false, grid = false, framestyle = :box, #yscale = :log10,
    linewidth = 1., color = :black,
    annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left)),
    left_margin = 2mm,
    )
# savefig("figure/chaosBorder/peffMin/peffMin_N.png")
# 加上加热率、饱和温度、李雅普诺夫指数（最大值和平均值）、CR、Peff<25占比
# 就是说明N越大，混沌间歇性越强，加热可能越弱

########################## Bw2 ##########################
using Plots
# Nk=21
# ω1 = 0.25
tanα =5.
Nk = 10
bw2s = range(0.005,0.25, length=50); # 波动磁场的振幅平方
ω1 = 0.05; # 频率范围
inner_optimizer = GradientDescent()

lower = zeros(Nk)
upper = 2pi*ones(Nk)
initial_x = pi*ones(Nk)

Peff_mins = zeros(length(bw2s))
Threads.@threads for bw2_i in eachindex(bw2s)
    bw2 = bw2s[bw2_i]
    # 计算波谱
    local bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
    local p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz
    # f(ψ) = peff(ψ, p0)
    local optimize_result = optimize(x->peff(x,p0), lower, upper, initial_x, Fminbox(inner_optimizer))
    Peff_mins[bw2_i] = Optim.minimum(optimize_result)
    # @info("Finished Nk=$Nk")
end
figid = 2
the_title = L"N="*"$(Nk), "*L"\omega_1/\Omega_i="*"$(ω1), "*L"\tan\alpha="*"$(tanα)"
p2 = plot(bw2s, Peff_mins, xlabel = L"B_w^2/B_0^2", 
    ylabel = L"P_{eff.}^{m}", title = the_title, 
    xlims = (0., maximum(bw2s)), ylims = (0, 30), 
    legend = false, grid = false, framestyle = :box, #yscale = :log10,
    linewidth = 1., color = :black,
    annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left)),
    left_margin = 2mm,
    )

########################## ω1 ##########################
using Plots
# Nk=21
# ω1 = 0.25
tanα =5.
Nk = 10
bw2 = 0.01; # 波动磁场的振幅平方
ω1s = range(0.005,0.25, length=50); # 频率范围
inner_optimizer = GradientDescent()

lower = zeros(Nk)
upper = 2pi*ones(Nk)
initial_x = pi*ones(Nk)

Peff_mins = zeros(length(bw2s))
Threads.@threads for ω1_i in eachindex(ω1s)
    ω1 = ω1s[ω1_i]
    # 计算波谱
    local bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
    local p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz
    # f(ψ) = peff(ψ, p0)
    local optimize_result = optimize(x->peff(x,p0), lower, upper, initial_x, Fminbox(inner_optimizer))
    Peff_mins[ω1_i] = Optim.minimum(optimize_result)
    # @info("Finished Nk=$Nk")
end
figid = 3
the_title = L"N="*"$(Nk), "*L"B_w^2/B_0^2="*"$(bw2), "*L"\tan\alpha="*"$(tanα)"
p3 = plot(ω1s, Peff_mins, xlabel = L"\omega_1/\Omega_i", 
    ylabel = L"P_{eff.}^{m}", title = the_title, 
    xlims = (0., maximum(ω1s)), ylims = (0, 80), 
    legend = false, grid = false, framestyle = :box, #yscale = :log10,
    linewidth = 1., color = :black,
    annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left)),
    right_margin = 5mm,
    )

########################## tanα ##########################
using Plots
# Nk=21
# ω1 = 0.25
tanαs = range(0.1, 10., length=100);
Nk = 10
bw2 = 0.05; # 波动磁场的振幅平方
ω1 = 0.05; # 频率范围
inner_optimizer = GradientDescent()

lower = zeros(Nk)
upper = 2pi*ones(Nk)
initial_x = pi*ones(Nk)

Peff_mins = zeros(length(tanαs))
Threads.@threads for tanα_i in eachindex(tanαs)
    tanα = tanαs[tanα_i]
    # 计算波谱
    local bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
    local p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz
    # f(ψ) = peff(ψ, p0)
    local optimize_result = optimize(x->peff(x,p0), lower, upper, initial_x, Fminbox(inner_optimizer))
    Peff_mins[tanα_i] = Optim.minimum(optimize_result)
    # @info("Finished Nk=$Nk")
end
figid = 4
the_title = L"N="*"$(Nk), "*L"B_w^2/B_0^2="*"$(bw2), "*L"\omega_1/\Omega_i="*"$(ω1)"
p4 = plot(tanαs, Peff_mins, xlabel = L"\tan\alpha", 
    ylabel = L"P_{eff.}^{m}", title = the_title, 
    xlims = (0., maximum(tanαs)), ylims = (0, 250), 
    legend = false, grid = false, framestyle = :box, #yscale = :log10,
    linewidth = 1., color = :black,
    annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left)),
    right_margin = 5mm,
    )

plot(p1, p2, p3, p4, layout = (2, 2), size = (800, 600), dpi=1200)
figname = "figure/peffMin_N_bw_ω1_tanα.png"
savefig(figname)


##############################################################
# 4. Peff min and CR in bw-ω1 space
##############################################################
################### Peff in bw2-ω1 space ###################
using Optim
using Plots
using Plots.PlotMeasures
#=
tanα =5.
Nks = [1,2,5,15]
bws2 = range(0., 0.5, length=100); # 波动磁场的振幅
ω1s = 0.005:0.005:0.5; # 频率范围
inner_optimizer = GradientDescent()

Peff_mins = zeros(length(bws2), length(ω1s), length(Nks))
@info("Starting peffMin calculation with tanα=$tanα")
for (i_k, Nk) in enumerate(Nks)
    lower = zeros(Nk)
    upper = 2pi*ones(Nk)
    initial_x = pi*ones(Nk)
    Threads.@threads for i_bw in eachindex(bws2)
        Threads.@threads for i_ω1 in eachindex(ω1s)
            # 计算波谱
            local bks, kx_ks, kz_ks = waveSpec_Lu2009(bws2[i_bw], tanα, ω1s[i_ω1], Nk) # bw2, tanα, ω1, Nk
            local p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz
            # f(ψ) = peff(ψ, p0)
            local optimize_result = optimize(x->peff(x,p0), lower, upper, initial_x, Fminbox(inner_optimizer))
            Peff_mins[i_bw, i_ω1, i_k] = Optim.minimum(optimize_result)
        end
        # @info("Finished i_bw=$(i_bw), Nk=$Nk")
    end
    @info("Finished Nk=$Nk")
end

save("data/chaosBorder/peffMin/peffMin_bw2_ω1_Nk_tanα$(tanα).jld2", "bws2", bws2,
"ω1s", ω1s, "Nks", Nks, "Peff_mins", Peff_mins, "tanα", tanα)
=#
@load "data/peffMin_bw2_ω1_Nk_tanα5.0.jld2" bws2 ω1s Nks Peff_mins
tanα = 5.0
ps = []
figid = 1
for (i_k, Nk) in enumerate(Nks)
    the_title = "N=$Nk"
    thep = heatmap(ω1s, bws2, Peff_mins[:, :, i_k], 
    xlabel = L"\omega_1/\Omega_i", ylabel = L"B_w^2/B_0^2", xlims = (0, 0.5), ylims = (0, 0.5),
        aspect_ratio = 1,
        title = the_title, colorbar = false, c=:rainbow, colorbar_title = L"P_{eff}^{m}",
        framestyle = :box, grid = false, legend = false, clims = (5, 50),
        annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left, :white),),
        )
    # contour!(thep, ω1s, bws2, cr[:, :, i_k], levels = [0.1], clabels=true,
    #     color = :blue, linewidth = 1.5, label = "N=$(Nk)", linestyle = :dash)
    push!(ps, thep)
    figid += 1
end
# plot(ps..., layout = (2, 2), size = (800, 600), dpi=1200)

cbx = [0.,1.]
cby = range(5,50, length=100)
cbz = repeat(cby, outer = (1,length(cbx)))
cb3 = heatmap(cbx, cby, cbz,
    color=:rainbow, grid = false, title = L"P_{eff}^{m}",
    framestyle = :box, legend=false, colorbar = false, clims = (5,50),
    xlims = (0, 1.),ylims = (5,50),
    yticks = [], xticks=[],
    top_margin = 1mm, bottom_margin = 6mm,
    left_margin = 0mm, right_margin = 0mm,)
cb3_2 = twinx(cb3)
yticks = [5,10,15,20,25,30,35,40,45,50]
heatmap!(cb3_2,xlims = (0, 1.),ylims = (5,50),
	color = :transparent,
	ticks = yticks,
)
for (i,they) in enumerate(yticks)
    plot!(cb3, cbx, [they,they], color = :black, linewidth = 1.5)
end

l = @layout [grid(2, 2) a{0.025w}]
plot(ps..., cb3, layout=l,
dpi = 1200,
size = (700, 680),
)
savefig("figure/peffMin_bw2_ω1_Nk_tanα$(tanα).png")

################### CR in bw2-ω1 space ###################
using Plots
using Plots.PlotMeasures
#=
tanα =5.
Nks = [1,2,5,15]
rules = [waveSpec1_rule, waveSpec2_rule, waveSpec5_rule, waveSpec15_rule]
bws2 = range(0., 0.5, length=50); # 波动磁场的振幅
ω1s = 0.01:0.01:0.5; # 频率范围
# bws2 = range(0., 0.2, length=10); # 波动磁场的振幅
# ω1s = 0.02:0.02:0.2; # 频率范围

r=1;
Ntheta=25
# Ntheta=10
theta = range(0., pi, length=Ntheta); # Initial phase
phi = 0
Nϕ = 100
# Nϕ = 50
ϕ = range(0., 2*pi, length=Nϕ); # Initial phase
lyapunov_T = 10000
Ttr = 100

λs = zeros(length(bws2), length(ω1s), length(Nks),Nϕ*Ntheta) # 最大李雅普诺夫指数

@info("Starting lyapunov calculation with tanα=$tanα")
for (i_k, Nk) in enumerate(Nks)
    @info ("Starting Nk=$Nk")
    # ψ0ks = 2pi*rand(Nk) # 初相位
    # ϕks = [ϕ[i].+ for i in 1:Nϕ] # 初相位加上ψ0ks
    u0s = [[2pi*rand(Nk)..., r*sin(thetai)*cos(phi),
      r*sin(thetai)*sin(phi), 
      r*cos(thetai)] # ψ x y z
      for _ in 1:Nϕ for thetai in theta] # ψ x y z
    bks, kx_ks, kz_ks = waveSpec_Lu2009(bws2[1], tanα, ω1s[1], Nk) # bw2, tanα, ω1, Nk
    p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz
    ds_spec = CoupledODEs(rules[i_k], u0s[1], p0; diffeq)
    systems = [deepcopy(ds_spec) for _ in 1:Threads.nthreads()-1]
    pushfirst!(systems, ds_spec)

    for i_bw in eachindex(bws2)
        for i_ω1 in eachindex(ω1s)
            local bks, kx_ks, kz_ks = waveSpec_Lu2009(bws2[i_bw], tanα, ω1s[i_ω1], Nk) # bw2, tanα, ω1, Nk
            local params = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz
            Threads.@threads for j in eachindex(u0s)
                system = systems[Threads.threadid()]
                set_parameters!(system, params)
                λs[i_bw, i_ω1, i_k, j] = lyapunov(system, lyapunov_T; Ttr = Ttr, u0=u0s[j])
            end
            @info("Finished i_bw=$(i_bw), i_ω1=$(i_ω1), Nk=$Nk")
        end
    end
end

save("data/chaosBorder/lyapunov/lyapunov_bw_ω1_tan5_random.jld2","bws2",bws2,"ω1s",ω1s,"Nks",Nks,"λs",λs,
    "tanα", tanα)
=#
@load "data/peffMin_bw2_ω1_Nk_tanα5.0.jld2" bws2 ω1s Nks Peff_mins
bws2_peff = bws2
ω1s_peff = ω1s
Nks_peff = Nks
@load "data/lyapunov_bw_ω1_tan5_random.jld2" bws2 ω1s Nks λs tanα
cr = mean(λs .> 0.001, dims=4)
ps = []
cr_level = 0.01
peff_level = 25
figid = 5
for (i_k, Nk) in enumerate(Nks)
    the_title = "N=$Nk"
    thep = heatmap(ω1s, bws2, cr[:, :, i_k], xlabel = L"\omega_1/\Omega_i", ylabel = L"B_w^2/B_0^2", 
        xlims = (0, 0.5), ylims = (0, 0.5),
        title = the_title, colorbar = false, 
        c=:speed, aspect_ratio = 1,
        framestyle = :box, grid = false, legend = false, clims = (0, 1),
        annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left, :white)),
        )
    contour!(thep, ω1s, bws2, cr[:, :, i_k], levels = [cr_level], clabels=true, 
        color = :blue, linewidth = 1.5, linestyle = :solid)
    p_2 = twinx(thep)
    contour!(p_2, ω1s_peff, bws2_peff, Peff_mins[:,:,i_k], levels = [peff_level], color = :red, linewidth = 1.5, linestyle = :dash,
        legend = :topright, xlims = (0., .5), ylims = (0., .5), colorbar = false,
        aspect_ratio = 1.,yticks=:none)
    plot!(p_2,[1.2,1.3],[1.2,1.3], label=L"CR="*"$cr_level", color = :blue, linewidth = 1.5, linestyle = :solid)
    plot!(p_2,[1.2,1.3],[1.2,1.3], label=L"P_{eff.}^m="*"$peff_level", color = :red, linewidth = 1.5, linestyle = :dash)
    push!(ps, thep)
    figid += 1
end

cbx = [0.,1.]
cby = range(0,1, length=100)
cbz = repeat(cby, outer = (1,length(cbx)))
cb3 = heatmap(cbx, cby, cbz,
    color=:speed, grid = false, title = "CR",
    framestyle = :box, legend=false, colorbar = false, clims = (0,1),
    xlims = (0, 1.),ylims = (0,1),
    yticks = [], xticks=[],
    top_margin = 1mm, bottom_margin = 6mm,
    left_margin = 0mm, right_margin = 0mm,)
cb3_2 = twinx(cb3)
yticks = [0.,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.]
heatmap!(cb3_2,xlims = (0, 1.),ylims = (0,1),
	color = :transparent,
	ticks = yticks,
)
for (i,they) in enumerate(yticks)
    plot!(cb3, cbx, [they,they], color = :black, linewidth = 1.5)
end

l = @layout [grid(2, 2) a{0.025w}]
plot(ps..., cb3, layout=l,
dpi = 1200,
size = (700, 680),
)

savefig("figure/lyapunov_bw_ω1_Nk_tanα$(tanα).png")

##############################################################
# 5. T vs t
##############################################################
using Plots
using Plots.PlotMeasures
rules = [waveSpec1_rule, waveSpec2_rule, waveSpec3_rule, waveSpec4_rule,
	waveSpec5_rule, waveSpec6_rule, waveSpec7_rule, waveSpec8_rule,
	waveSpec9_rule, waveSpec10_rule, waveSpec11_rule, waveSpec12_rule,
	waveSpec13_rule, waveSpec14_rule, waveSpec15_rule, waveSpec16_rule,
	waveSpec17_rule, waveSpec18_rule, waveSpec19_rule, waveSpec20_rule,
	waveSpec21_rule, waveSpec22_rule, waveSpec23_rule, waveSpec24_rule,
	waveSpec25_rule, waveSpec26_rule, waveSpec27_rule, waveSpec28_rule,
	waveSpec29_rule, waveSpec30_rule]

Nks=[1, 2,5,10,15,25]
# Nks=[10,]
ω1 = 0.1
tanα = 5.0
bw2 = 0.15
Δt = 2pi/250
T = 2pi*30+Δt # Total time
Nϕ = 20
ts = 0:Δt:T
N_2pi = findfirst(ts .>= 2pi)

β = 0.0 #vth^2/VA^2
# 初始速度麦氏分布 vth=sqrt(2T/m)
v0 = [sqrt(β/2) .* randn(3) .+ [0.0, 0.0, -1.0] for _ in 1:500] # 初始速度
# the_title = L"B_w^2="*"$(bw2), "*L"\omega_1="*"$(ω1), "*L"\tan\alpha="*"$(tanα)"
the_title = L"\beta="*"$(β)"
lr10 = []
slope10 = []
figid = 1
p1 = plot([2pi,2pi],[0,1], xlabel = L"t~~[1/\Omega_i]", ylabel = L"T~~[m_i v_A^2]", title = the_title,
	xlims = (0, maximum(ts)), ylims = (0, 1), label=L"t=2\pi/\Omega_i", linestyle=:dash, color=:black,
	annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left)),
	legend = :bottomright, grid = false, framestyle = :box,)
for Nk in Nks
	rule = rules[Nk]

	bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
	p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz

	# ϕ = range(0., 2*pi, length=Nϕ); # Initial phase
	# ψ0ks = zeros(Nk) # 初相位
	# ϕks = [ϕ[i].+ψ0ks for i in 1:Nϕ] # 初相位加上ψ0ks
	# rand initial phase
	ϕks = [2pi*rand(Nk) for _ in 1:Nϕ]

	# u0s = [[ϕk..., 0.,
	#       0., 
	#       -1.] # ψ x y z
	#       for ϕk in ϕks] # ψ x y z
	u0s = [[2pi*rand(Nk)..., v0i...] # ψ vx vy vz
		   for _ in 1:Nϕ for v0i in v0] # ψ vx vy vz
	ds_spec = CoupledODEs(rule, u0s[1], p0; diffeq)
	systems = [deepcopy(ds_spec) for _ in 1:(Threads.nthreads()-1)]
	pushfirst!(systems, ds_spec)
	Xs = zeros(length(ts), length(u0s[1]), length(u0s)) # time values 粒子

	Threads.@threads for i in eachindex(u0s)
		system = systems[Threads.threadid()]
		X_traj, _ = trajectory(system, T, u0s[i]; Δt = Δt)
		Xs[:, :, i] = Matrix(X_traj) # Convert to matrix for easier manipulation
	end

	vs_mean = dropdims(mean(Xs[:, (Nk+1):(Nk+3), :], dims = 3), dims = 3) # vx, vy, vz
	Ts = 1 .- sum(abs2, vs_mean, dims = 2)

	if Nk==10
		xs = ts[N_2pi:end]
		ys = Ts[N_2pi:end]
		lrs, slopes = linear_regions(xs, ys, dxi=Int(round(5pi/Δt)), tol=0.8)
		global lr10 = lrs[1]
		global slope10 = slopes[1]
	end

	plot!(p1, ts, Ts, linewidth = 1.0, label = "N=$(Nk)")
	@info("Finished Nk=$Nk")
end
Q = round(slope10, digits=3)
thetext = L"Q=\dot{T}="*"$Q"*L"\Omega_i m_i v_A^2"
plot!(p1, ts[1200:3000], slope10.*(ts[1200:3000].-ts[1200:3000][1]).+0.37,
	linewidth = 1.0, linestyle = :solid, color = :black, label =:none,
	annotation = ((0.27, 0.4), text(thetext, 10, :left, :bottom)))


figid += 1
β = 0.01 #vth^2/VA^2
# 初始速度麦氏分布 vth=sqrt(2T/m)
v0 = [sqrt(β/2) .* randn(3) .+ [0.0, 0.0, -1.0] for _ in 1:500] # 初始速度
# the_title = L"B_w^2="*"$(bw2), "*L"\omega_1="*"$(ω1), "*L"\tan\alpha="*"$(tanα)"
the_title = L"\beta="*"$(β)"
p2 = plot([2pi,2pi],[0,1],xlabel = L"t~~[1/\Omega_i]", ylabel = L"T~~[m_i v_A^2]", title = the_title,
	xlims = (0, maximum(ts)), ylims = (0, 1), label=L"t=2\pi/\Omega_i", linestyle=:dash, color=:black,
	annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left)),
	legend = :bottomright, grid = false, framestyle = :box,)
for Nk in Nks
	rule = rules[Nk]

	bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
	p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz

	# ϕ = range(0., 2*pi, length=Nϕ); # Initial phase
	# ψ0ks = zeros(Nk) # 初相位
	# ϕks = [ϕ[i].+ψ0ks for i in 1:Nϕ] # 初相位加上ψ0ks
	# rand initial phase
	ϕks = [2pi*rand(Nk) for _ in 1:Nϕ]

	# u0s = [[ϕk..., 0.,
	#       0., 
	#       -1.] # ψ x y z
	#       for ϕk in ϕks] # ψ x y z
	u0s = [[2pi*rand(Nk)..., v0i...] # ψ vx vy vz
		   for _ in 1:Nϕ for v0i in v0] # ψ vx vy vz
	ds_spec = CoupledODEs(rule, u0s[1], p0; diffeq)
	systems = [deepcopy(ds_spec) for _ in 1:(Threads.nthreads()-1)]
	pushfirst!(systems, ds_spec)
	Xs = zeros(length(ts), length(u0s[1]), length(u0s)) # time values 粒子

	Threads.@threads for i in eachindex(u0s)
		system = systems[Threads.threadid()]
		X_traj, _ = trajectory(system, T, u0s[i]; Δt = Δt)
		Xs[:, :, i] = Matrix(X_traj) # Convert to matrix for easier manipulation
	end

	vs_mean = dropdims(mean(Xs[:, (Nk+1):(Nk+3), :], dims = 3), dims = 3) # vx, vy, vz
	v2s = dropdims(sum(abs2, Xs[:, (Nk+1):(Nk+3), :], dims = 2),dims=2) # vx^2, vy^2, vz^2
	v2s_mean = mean(v2s, dims = 2) # vx^2, vy^2, vz^2
	Ts = v2s_mean .- sum(abs2, vs_mean, dims = 2)

	
	plot!(p2, ts, Ts, linewidth = 1.0, label = "N=$(Nk)")
	@info("Finished Nk=$Nk")
end

plot(p1,p2, layout = (2,1), size = (600, 600), dpi=1200)
savefig("figure/tempTime_bw2_$(bw2)_ω$(ω1)_tanα$(tanα)_β$(0.0)_and_$(0.01).png")

##############################################################
# 6. distribution of \mu vs time
##############################################################
using Plots
using Plots.PlotMeasures
gr()
rules = [waveSpec1_rule, waveSpec2_rule, waveSpec3_rule, waveSpec4_rule,
	waveSpec5_rule, waveSpec6_rule, waveSpec7_rule, waveSpec8_rule,
	waveSpec9_rule, waveSpec10_rule, waveSpec11_rule, waveSpec12_rule,
	waveSpec13_rule, waveSpec14_rule, waveSpec15_rule, waveSpec16_rule,
	waveSpec17_rule, waveSpec18_rule, waveSpec19_rule, waveSpec20_rule,
	waveSpec21_rule, waveSpec22_rule, waveSpec23_rule, waveSpec24_rule,
	waveSpec25_rule, waveSpec26_rule, waveSpec27_rule, waveSpec28_rule,
	waveSpec29_rule, waveSpec30_rule]

Nks=[10,]
ω1 = 0.25
tanα = 5.0
bw2 = 0.09
β = 0.0 #vth^2/VA^2
# 初始速度麦氏分布 vth=sqrt(2T/m)
v0 = [sqrt(β/2) .* randn(3) .+ [0.0, 0.0, -1.0] for _ in 1:1] # 初始速度
Δt = 2pi/250
T = 2pi*200+Δt # Total time
# T=200
Nϕ = 1e4
ts = 0:Δt:T
lyapunov_T = 10000

# histogram of magnetic moment
μEdges = 0:0.01:1.0
μEdges_center = (μEdges[1:(end-1)] .+ μEdges[2:end]) ./ 2
vzEdges = -1:0.01:1.0
vzEdges_center = (vzEdges[1:(end-1)] .+ vzEdges[2:end]) ./ 2

Nk = 10
rule = rules[Nk]

bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz

u0s = [[2pi*rand(Nk)..., v0i...] # ψ vx vy vz
	   for _ in 1:Nϕ for v0i in v0] # ψ vx vy vz
ds_spec = CoupledODEs(rule, u0s[1], p0; diffeq)
systems = [deepcopy(ds_spec) for _ in 1:(Threads.nthreads()-1)]
pushfirst!(systems, ds_spec)
Xs = zeros(length(ts), length(u0s[1]), length(u0s)) # time values 粒子
μGyro = zeros(length(ts), length(u0s)) # time values 粒子
μHist = zeros(length(μEdges)-1, length(ts)) # histogram of magnetic moment
μStd = zeros(length(ts)) # std of magnetic moment
μVar = zeros(length(ts)) # var of magnetic moment
μAvg = zeros(length(ts)) # avg of magnetic moment
vzHist = zeros(length(vzEdges)-1, length(ts)) # histogram of vz
λs = zeros(length(u0s)) # 最大李雅普诺夫指数

Threads.@threads for i in eachindex(u0s)
	system = systems[Threads.threadid()]
	X_traj, _ = trajectory(system, T, u0s[i]; Δt = Δt)
	bs = [[0.0, 0.0, 1.0] .+ b_wave(X_traj[xi][1:Nk], p0) for xi in 1:length(ts)]
	bs = reduce(hcat, bs)'
	bNorms = vec(sqrt.(sum(abs2, bs, dims = 2)))
	Xs[:, :, i] = Matrix(X_traj) # Convert to matrix for easier manipulation
	v_parallel = vec(sum(Xs[:, (Nk+1):(Nk+3), i] .* bs, dims = 2)) ./ bNorms
	μGyro[:, i] = 0.5 * (1 .- v_parallel .^ 2) ./ bNorms
    λs[i] = lyapunov(system, lyapunov_T; Ttr = 2pi, u0=u0s[i])
end
Threads.@threads for ti in 1:length(ts)
	μHist[:, ti] = normalize(StatsBase.fit(Histogram, μGyro[ti, :], μEdges), mode = :pdf).weights
	μStd[ti] = std(μGyro[ti, :])
	μVar[ti] = var(μGyro[ti, :])
	μAvg[ti] = mean(μGyro[ti, :])
	vzHist[:, ti] = normalize(StatsBase.fit(Histogram, Xs[ti, Nk+3, :], vzEdges), mode = :pdf).weights
end

vzs = Xs[:, Nk+3, :] # time values of vz
# vzAvg = mean(vzs, dims = 2) |> x->dropdims(x, dims=2)

vs_mean = dropdims(mean(Xs[:, (Nk+1):(Nk+3), :], dims = 3), dims = 3) # vx, vy, vz
v2s_mean = dropdims(mean(Xs[:, (Nk+1):(Nk+3), :].^2, dims = 3), dims = 3) # vx^2, vy^2, vz^2
Ts = 1 .- sum(abs2, vs_mean, dims = 2)
Tperps = 0.5*( v2s_mean[:,1] .+ v2s_mean[:,2] .- (vs_mean[:,1].^2 .+ vs_mean[:,2].^2) )
Tpars = v2s_mean[:,3] .- vs_mean[:,3].^2


the_title = L"B_w^2/B_0^2="*"$(bw2), "*L"\omega_1/\Omega_i="*"$(ω1), "*L"\tan\alpha="*"$(tanα)"
heatmap(ts, μEdges_center, μHist; xlabel = L"t~~[\Omega_i]", ylabel = L"\mu_m^*"*"  "*L"&"*"  "*L"T/m_i v_A^2",
	title = the_title, xlims = (0, 200), ylims = (0, 1), clim = (0, 5.), colorbar = true,
	colorbar_title = "PDF", legend = :topright, grid = false,
	right_margin = 5mm,
	color = :rainbow, dpi = 1200, size = (550, 300), framestyle = :box)
plot!(ts, Ts, linewidth = 2.0, color = :red, label = L"T/m_i v_A^2")
# plot!([2pi, 2pi], [0.0, 1.0], label = "t=2π", linestyle = :dash, color = :black, )
plot!(ts, μStd, linewidth = 2.0, color = :black, label = L"\sigma_{\mu_m^*}^2")
plot!(ts, μAvg, linewidth = 2.0, color = :yellow, label = L"\langle\mu_m^*\rangle")

figname = "figure/muHist_bw2_$(bw2)_ω$(ω1)_tanα$(tanα)_β$(β)_N$(Nk)_1.png"
savefig(figname)

##############################################################
# 7. VDF
##############################################################
ε = pi/50
n_ε = zeros(size(Xs, 3))
Nt_25 = findfirst(ts .>= 25)
Xs_25 = Xs[Nt_25, Nk+1:(Nk+3), :]
# 计算两个点之间的夹角，判断每个点夹角ε领域内有多少其他点
Threads.@threads for i in eachindex(n_ε)
	dots = sum(Xs_25[:,i] .* Xs_25, dims=1)
	dots[dots.>1] .= 1.0 # 修正数值误差导致的acos输入>1的情况
	local delta = vec(acos.(dots))
	n_ε[i] = sum(delta .< ε)-1
end

figid = 1 
p1 = scatter(Xs[Nt_25, Nk+1, :], Xs[Nt_25, Nk+2, :], Xs[Nt_25, Nk+3, :],
	zcolor = log10.(n_ε.+1),  # Color by vz
	xlabel = L"v_x/v_A", ylabel = L"v_y/v_A", zlabel = L"v_z/v_A",
	# title = "t=25",
	xlims = (-1, 1), ylims = (-1, 1), zlims = (-1, 1),
	legend = false, grid = true, framestyle = :box, #yscale = :log10,
	markersize = 1.5, color = :amp, markerstrokewidth = 0.0,
	colorbar = false,
	right_margin = 0mm, left_margin = 0mm,
	)
plot!([-1,1,1], [-1,-1,1], [1,1,1], linestyle = :solid, color = :black)
plot!([1,1],[-1,-1],[1,-1], linestyle = :solid, color = :black)
scatter!([0,],[0,],[0,], markersize=5, color=:red, markerstrokewidth=0.0)
plot!([0,0],[0,0],[-1,0], linestyle = :dash, color = :red)
plot!([0,sin(pi/12)],[0,0],[0,-cos(pi/12)], linestyle = :dash, color = :red)
plot!([0,0.2*sin(pi/12)],[0,0],[-0.2,-0.2*cos(pi/12)], linestyle = :dash, color = :red)
annotate!(.02, 0., -0.3, text(L"\delta", 12, :left, :top, :red))
annotate!(-1., -0.9, 1.4, text(figIds[figid], 12, :left, :top))
annotate!(0., 1., 1.3, text(L"t=25/\Omega_i", 12, :left, :top))
cbx = [0.,1.]
cmin = 1; cmax = maximum(n_ε)+1
cby = range(log10(cmin), log10(cmax), length=100)
cbz = repeat(cby, outer = (1,length(cbx)))
cb3 = heatmap(cbx, cby, cbz,
    color=:amp, grid = false, title = "Count",
    framestyle = :box, legend=false, colorbar = false, clims = (log10(cmin), log10(cmax)),
    xlims = (0, 1.),ylims = (log10(cmin), log10(cmax)),
    yticks = [], xticks=[],
    top_margin = 2mm, bottom_margin = 2mm,
    left_margin = 0mm, right_margin = 0mm,)
cb3_2 = twinx(cb3)
yticks = [0,log10(2),log10(4),log10(8),log10(16),log10(32),log10(64),log10(128),log10(256)]
heatmap!(cb3_2,xlims = (0, 1.),ylims = (log10(cmin), log10(cmax)),
	color = :transparent,
	ticks = (yticks, [1, 2, 4, 8, 16, 32, 64, 128, 256]),
)
for (i,they) in enumerate(yticks)
    plot!(cb3, cbx, [they,they], color = :black, linewidth = 1.5)
end

figid += 1
xs_plot = collect(-sin(pi/6):0.01:sin(pi/6))
ys_plot = collect(-sin(pi/6):0.01:sin(pi/6))
Xs_plot = [x for x in xs_plot for _ in ys_plot]
Ys_plot = [y for _ in xs_plot for y in ys_plot]
Zs_plot = -sqrt.(abs.(1 .- Xs_plot.^2 .- Ys_plot.^2))
isin = Xs_plot.^2 .+ Ys_plot.^2 .<= sin(pi/6)^2
Zs_plot[.!isin] .= NaN
function sphere(r, C)   # r: radius; C: center [cx,cy,cz]
    n = 100
    u = range(-π, π; length = n)
    v = range(0, π; length = n)
    x = C[1] .+ r*cos.(u) * sin.(v)'
    y = C[2] .+ r*sin.(u) * sin.(v)'
    z = C[3] .+ r*ones(n) * cos.(v)'
    return x, y, z
end
p2 = surface(sphere(0.99, [0,0,0]), alpha=0.1, color=:gray, colorbar=false)
surface!(Xs_plot, Ys_plot, Zs_plot, alpha=0.5,
	xlabel = L"v_x/v_A", ylabel = L"v_y/v_A", zlabel = L"v_z/v_A",
	xlims = (-1, 1), ylims = (-1, 1), zlims = (-1, 1),
	legend = false, grid = true, framestyle = :box, #yscale = :log10,
	color = :blue,
	right_margin = 0mm, left_margin = 0mm,)
plot!([-1,1,1], [-1,-1,1], [1,1,1], linestyle = :solid, color = :black)
plot!([1,1],[-1,-1],[1,-1], linestyle = :solid, color = :black)
scatter!([0,],[0,],[0,], markersize=5, color=:red, markerstrokewidth=0.0)
plot!([0,0],[0,0],[-1,0], linestyle = :dash, color = :red)
plot!([0,sin(pi/6)],[0,0],[0,-cos(pi/6)], linestyle = :dash, color = :red)
plot!([0,0.2*sin(pi/6)],[0,0],[-0.2,-0.2*cos(pi/6)], linestyle = :dash, color = :red)
annotate!(.05, 0., -0.3, text(L"\delta", 12, :left, :top, :red))
annotate!(-1., -0.9, 1.4, text(figIds[figid], 12, :left, :top))

l = @layout [a b{0.025w} c]
plot(p1,cb3,p2, layout=l,
dpi = 1200,
size = (850, 400),
)

savefig("figure/vxyz_t25_bw2_$(bw2)_ω$(ω1)_tanα$(tanα)_β$(β)_N$(Nk).png")

##############################################################
# 8. aisotropy vs time
##############################################################
figid = 1
p1 = plot(x->(1+2cos(x*pi)/(1-cos(x*pi))), 0, 1, xlabel = L"\delta~~[\pi]",
	ylabel = L"\dot{T}_\perp/\dot{T}_\parallel",
	xlims = (0, 1), ylims = (0, 10),
	legend = false, grid = false, framestyle = :box, #yscale = :log10,
	left_margin = 2mm, right_margin = 2mm,
	linewidth = 1., color = :black, dpi=1200, size = (600, 300),
	annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left)),)
plot!([0.5, 0.5], [0, 10], linestyle = :dash, color = :black)
plot!([0, 1], [1, 1], linestyle = :dash, color = :black)
# savefig("figure/heating/paraPerpHeatingRatio.png")
figid += 1
f_t_perp(x) = (-cos(x*pi)^2-cos(x*pi)+2)/6
f_t_para(x) = (cos(x*pi)^2-2*cos(x*pi)+1)/12
p2 = plot(f_t_para, 0, 1, xlabel = L"\delta~~[\pi]",
	# ylabel = L"T_\parallel~~[m_i v^2]",
	ylabel = L"T~~[m_i v^2]", label = L"T_\parallel",
	legend = :bottomright,
	xlims = (0, 1), ylims = (0, 0.5),
	grid = false, framestyle = :semi, #yscale = :log10,
	left_margin = 2mm, right_margin = 2mm,
	linewidth = 1., color = :black, dpi=1200, size = (600, 300),
	annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left)),)
# p2_2 = twinx(p2)
plot!(p2, f_t_perp, 0, 1, linewidth = 1.0, color = :red,
		label = L"T_\perp",
)
# savefig("figure/heating/paraPerpTemp_theory.png")
figid += 1
cosδ = -[quantile(vzs[i,:],0.9) for i in 1:length(ts)]
δ = acos.(cosδ)
the_title = L"B_w^2/B_0^2="*"$(bw2), "*L"\omega_1/\Omega_i="*"$(ω1), "*L"\tan\alpha="*"$(tanα)"
p3 = plot(ts, Tpars, xlabel = L"t~~[\Omega_i]", 
	# ylabel = L"T_\parallel~~[m_i v_A^2]", 
	ylabel = L"T~~[m_i v_A^2]", label = L"T_\parallel",
	title = the_title,
	legend = :bottomright,
	xlims = (0, 1000), ylims = (0, .4),
	grid = false, framestyle = :semi, #yscale = :log10,
	left_margin = 2mm, right_margin = 2mm,
	linewidth = 1., color = :black, dpi=1200, size = (550, 300),
	annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left)),)
plot!(p3, ts, Tperps, linewidth = 1.0, color = :red,
	label = L"T_\perp",
)
p3_2 = twinx(p3)
plot!(p3_2, ts, δ./pi, linewidth = 1.0, linestyle = :dash, color = :blue,
	ylabel = L"\delta~~[\pi]", xlims = (0, 1000), ylims = (0, 1),
	framestyle = :semi,
	legend = false, 
	yguidefontcolor=:blue,
	foreground_color_axis = :blue,
	foreground_color_border = :blue,
	foreground_color_text = :blue,)
p=plot(p1,p2,p3, layout = (3,1), size = (600, 600), dpi=1200)
# plot!(p, [2pi, 2pi], [0, 1], label = "t=2π", linestyle = :dash, color = :black)
# plot!(ts, μAvg, linewidth = 1.0, color = :blue, label = L"\langle\mu\rangle")
figname = "figure/paraPerpTime_bw2_$(bw2)_ω$(ω1)_tanα$(tanα)_β$(β)_N$(Nk)_4.png"
savefig(p, figname)

##############################################################
# 9. Q vs quantities
###############################################################
####################### 考虑不同的bw ############################
#=
rules = [waveSpec1_rule, waveSpec2_rule, waveSpec3_rule, waveSpec4_rule,
	waveSpec5_rule, waveSpec6_rule, waveSpec7_rule, waveSpec8_rule,
	waveSpec9_rule, waveSpec10_rule, waveSpec11_rule, waveSpec12_rule,
	waveSpec13_rule, waveSpec14_rule, waveSpec15_rule, waveSpec16_rule,
	waveSpec17_rule, waveSpec18_rule, waveSpec19_rule, waveSpec20_rule,
	waveSpec21_rule, waveSpec22_rule, waveSpec23_rule, waveSpec24_rule,
	waveSpec25_rule, waveSpec26_rule, waveSpec27_rule, waveSpec28_rule,
	waveSpec29_rule, waveSpec30_rule]

ω1 = 0.15
tanα = 5.0
bw2 = 0.1
β = 0.0 #vth^2/VA^2
# 初始速度麦氏分布 vth=sqrt(2T/m)
v0 = [sqrt(β/2) .* randn(3) .+ [0.0, 0.0, -1.0] for _ in 1:1] # 初始速度
Δt = 2pi/250
T = 500
Nϕ = 1e4
ts = 0:Δt:T

# histogram of magnetic moment

Nk = 10
rule = rules[Nk]

bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz

u0s = [[2pi*rand(Nk)..., v0i...] # ψ vx vy vz
	   for _ in 1:Nϕ for v0i in v0] # ψ vx vy vz
ds_spec = CoupledODEs(rule, u0s[1], p0; diffeq)
systems = [deepcopy(ds_spec) for _ in 1:(Threads.nthreads()-1)]
pushfirst!(systems, ds_spec)

bw2s = range(0., 0.25, length=50)
# bw2s = [0.02,0.1,0.15,0.2]
dTdt = zeros(length(bw2s))

Threads.@threads for i in eachindex(bw2s)
# for i in eachindex(bw2s)
	local bw2 = bw2s[i]
	system = systems[Threads.threadid()]
	local bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2s[i], tanα, ω1, Nk) # bw2, tanα, ω1, Nk
	param = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz	
	set_parameters!(system, param)
	local pds = ParallelDynamicalSystem(system, u0s)
	local vs = zeros(length(ts), length(u0s), 3) # time values of velocity
	for ti in eachindex(ts)
		X = current_states(pds)
		X = reduce(hcat, X)'
		vs[ti, :, :] = X[:, (Nk+1):(Nk+3)]
		step!(pds, Δt, true)
	end

	v_mean = dropdims(mean(vs, dims = 2), dims = 2) # vx, vy, vz
	temp = 1 .- sum(abs2, v_mean, dims = 2)
	N_2pi = findfirst(ts .>= 2pi)
	xs = ts[N_2pi:end]
	ys = temp[N_2pi:end]
	lrs, slopes = linear_regions(xs, ys, dxi=Int(round(5pi/Δt)), tol=0.8)
	dTdt[i] = slopes[1]
	@info("Finished bw_i=$(i)")
end
@save "data/heating/heatingRate/dTdt/dTdt_bw2_ω$(ω1)_tanα$(tanα)_β$(β)_N$(Nk)_testParticle10000.jld2" bw2s dTdt

####################### 考虑不同的ω1 ############################
# ω1>0.25时，加热太快不适合计算加热率
using Plots
using Plots.PlotMeasures
rules = [waveSpec1_rule, waveSpec2_rule, waveSpec3_rule, waveSpec4_rule,
	waveSpec5_rule, waveSpec6_rule, waveSpec7_rule, waveSpec8_rule,
	waveSpec9_rule, waveSpec10_rule, waveSpec11_rule, waveSpec12_rule,
	waveSpec13_rule, waveSpec14_rule, waveSpec15_rule, waveSpec16_rule,
	waveSpec17_rule, waveSpec18_rule, waveSpec19_rule, waveSpec20_rule,
	waveSpec21_rule, waveSpec22_rule, waveSpec23_rule, waveSpec24_rule,
	waveSpec25_rule, waveSpec26_rule, waveSpec27_rule, waveSpec28_rule,
	waveSpec29_rule, waveSpec30_rule]

ω1 = 0.05
tanα = 5.0
bw2 = 0.15
β = 0.0 #vth^2/VA^2
# 初始速度麦氏分布 vth=sqrt(2T/m)
v0 = [sqrt(β/2) .* randn(3) .+ [0.0, 0.0, -1.0] for _ in 1:1] # 初始速度
Δt = 2pi/250
T = 500
Nϕ = 1e4
ts = 0:Δt:T

# histogram of magnetic moment

Nk = 10
rule = rules[Nk]

bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz

u0s = [[2pi*rand(Nk)..., v0i...] # ψ vx vy vz
	   for _ in 1:Nϕ for v0i in v0] # ψ vx vy vz
ds_spec = CoupledODEs(rule, u0s[1], p0; diffeq)
systems = [deepcopy(ds_spec) for _ in 1:(Threads.nthreads()-1)]
pushfirst!(systems, ds_spec)

ω1s = range(0.0025, 0.25, length=50)
# ω1s = [0.05,0.15,0.25]
dTdt = zeros(length(ω1s))

Threads.@threads for i in eachindex(ω1s)
# for i in eachindex(ω1s)
	local ω1 = ω1s[i]
	system = systems[Threads.threadid()]
	local bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1s[i], Nk) # bw2, tanα, ω1, Nk
	param = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz	
	set_parameters!(system, param)
	local pds = ParallelDynamicalSystem(system, u0s)
	local vs = zeros(length(ts), length(u0s), 3) # time values of velocity
	for ti in eachindex(ts)
		X = current_states(pds)
		X = reduce(hcat, X)'
		vs[ti, :, :] = X[:, (Nk+1):(Nk+3)]
		step!(pds, Δt, true)
	end

	v_mean = dropdims(mean(vs, dims = 2), dims = 2) # vx, vy, vz
	temp = 1 .- sum(abs2, v_mean, dims = 2)
	N_2pi = findfirst(ts .>= 2pi)
	xs = ts[N_2pi:end]
	ys = temp[N_2pi:end]
	lrs, slopes = linear_regions(xs, ys, dxi=Int(round(5pi/Δt)), tol=0.8)
	dTdt[i] = slopes[1]
end
@save "data/heating/heatingRate/dTdt/dTdt_ω1_bw2$(bw2)_tanα$(tanα)_β$(β)_N$(Nk)_testParticle10000.jld2" ω1s dTdt


####################### 考虑不同的tanα ############################
# ω1>0.25时，加热太快不适合计算加热率
using Plots
using Plots.PlotMeasures
rules = [waveSpec1_rule, waveSpec2_rule, waveSpec3_rule, waveSpec4_rule,
	waveSpec5_rule, waveSpec6_rule, waveSpec7_rule, waveSpec8_rule,
	waveSpec9_rule, waveSpec10_rule, waveSpec11_rule, waveSpec12_rule,
	waveSpec13_rule, waveSpec14_rule, waveSpec15_rule, waveSpec16_rule,
	waveSpec17_rule, waveSpec18_rule, waveSpec19_rule, waveSpec20_rule,
	waveSpec21_rule, waveSpec22_rule, waveSpec23_rule, waveSpec24_rule,
	waveSpec25_rule, waveSpec26_rule, waveSpec27_rule, waveSpec28_rule,
	waveSpec29_rule, waveSpec30_rule]

ω1 = 0.2
tanα = 5.0
bw2 = 0.15
β = 0.0 #vth^2/VA^2
# 初始速度麦氏分布 vth=sqrt(2T/m)
v0 = [sqrt(β/2) .* randn(3) .+ [0.0, 0.0, -1.0] for _ in 1:1] # 初始速度
Δt = 2pi/250
T = 500
Nϕ = 1e4
ts = 0:Δt:T

# histogram of magnetic moment

Nk = 10
rule = rules[Nk]

bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz

u0s = [[2pi*rand(Nk)..., v0i...] # ψ vx vy vz
	   for _ in 1:Nϕ for v0i in v0] # ψ vx vy vz
ds_spec = CoupledODEs(rule, u0s[1], p0; diffeq)
systems = [deepcopy(ds_spec) for _ in 1:(Threads.nthreads()-1)]
pushfirst!(systems, ds_spec)

tanαs = range(0.1, 30, length=50)
# ω1s = [0.01,0.05,0.15,0.25,0.5]
dTdt = zeros(length(tanαs))

Threads.@threads for i in eachindex(tanαs)
# for i in eachindex(ω1s)
	local tanα = tanαs[i]
	system = systems[Threads.threadid()]
	local bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
	param = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz	
	set_parameters!(system, param)
	local pds = ParallelDynamicalSystem(system, u0s)
	local vs = zeros(length(ts), length(u0s), 3) # time values of velocity
	for ti in eachindex(ts)
		X = current_states(pds)
		X = reduce(hcat, X)'
		vs[ti, :, :] = X[:, (Nk+1):(Nk+3)]
		step!(pds, Δt, true)
	end

	v_mean = dropdims(mean(vs, dims = 2), dims = 2) # vx, vy, vz
	temp = 1 .- sum(abs2, v_mean, dims = 2)
	N_2pi = findfirst(ts .>= 2pi)
	xs = ts[N_2pi:end]
	ys = temp[N_2pi:end]
	lrs, slopes = linear_regions(xs, ys, dxi=Int(round(5pi/Δt)), tol=0.8)
	dTdt[i] = slopes[1]
end
@save "data/heating/heatingRate/dTdt/dTdt_tanα_bw2$(bw2)_ω$(ω1)_β$(β)_N$(Nk)_testParticle10000.jld2" tanαs dTdt

####################### 考虑不同的初速度v ############################
using Plots
using Plots.PlotMeasures
rules = [waveSpec1_rule, waveSpec2_rule, waveSpec3_rule, waveSpec4_rule,
	waveSpec5_rule, waveSpec6_rule, waveSpec7_rule, waveSpec8_rule,
	waveSpec9_rule, waveSpec10_rule, waveSpec11_rule, waveSpec12_rule,
	waveSpec13_rule, waveSpec14_rule, waveSpec15_rule, waveSpec16_rule,
	waveSpec17_rule, waveSpec18_rule, waveSpec19_rule, waveSpec20_rule,
	waveSpec21_rule, waveSpec22_rule, waveSpec23_rule, waveSpec24_rule,
	waveSpec25_rule, waveSpec26_rule, waveSpec27_rule, waveSpec28_rule,
	waveSpec29_rule, waveSpec30_rule]

ω1 = 0.25
tanα = 5.0
bw2 = 0.15
β = 0.0 #vth^2/VA^2
# 初始速度麦氏分布 vth=sqrt(2T/m)
v0 = [sqrt(β/2) .* randn(3) .+ [0.0, 0.0, -1.] for _ in 1:1] # 初始速度
Δt = 2pi/250
T = 500
Nϕ = 1e4
ts = 0:Δt:T

# histogram of magnetic moment

Nk = 10
rule = rules[Nk]

bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz

u0s = [[2pi*rand(Nk)..., v0i...] # ψ vx vy vz
	   for _ in 1:Nϕ for v0i in v0] # ψ vx vy vz
ds_spec = CoupledODEs(rule, u0s[1], p0; diffeq)
systems = [deepcopy(ds_spec) for _ in 1:(Threads.nthreads()-1)]
pushfirst!(systems, ds_spec)

v_drifts = range(-1.2, 0., length=50)
# v_drifts = [-1.2,]
dTdt = zeros(length(v_drifts))

Threads.@threads for i in eachindex(v_drifts)
# for i in eachindex(v_drifts)
	local v_drift = v_drifts[i]
	local v0 = [sqrt(β/2) .* randn(3) .+ [0.0, 0.0, v_drift] for _ in 1:1] # 初始速度
	local u0s = [[2pi*rand(Nk)..., v0i...] # ψ vx vy vz
		   for _ in 1:Nϕ for v0i in v0] # ψ vx vy vz
	system = systems[Threads.threadid()]
	local pds = ParallelDynamicalSystem(system, u0s)
	local vs = zeros(length(ts), length(u0s), 3) # time values of velocity
	for ti in eachindex(ts)
		X = current_states(pds)
		X = reduce(hcat, X)'
		vs[ti, :, :] = X[:, (Nk+1):(Nk+3)]
		step!(pds, Δt, true)
	end

	v_mean = dropdims(mean(vs, dims = 2), dims = 2) # vx, vy, vz
	temp = v_drift^2 .- sum(abs2, v_mean, dims = 2)
	N_2pi = findfirst(ts .>= 2pi)
	xs = ts[N_2pi:end]
	ys = temp[N_2pi:end]
	lrs, slopes = linear_regions(xs, ys, dxi=Int(round(5pi/Δt)), tol=0.8)
	dTdt[i] = slopes[1]
end

filename = "data/heating/heatingRate/dTdt/dTdt_v_ω$(ω1)_bw2_$(bw2)_tanα$(tanα)_β$(β)_N$(Nk)_testParticle10000.jld2"
@save filename v_drifts dTdt ω1 bw2 tanα β Nk
=#


#################### 一起画出加热率对不同参数的依赖 ######################
using Plots
using Plots.PlotMeasures
figid = 1
@load "data/dTdt_bw2_ω0.15_tanα5.0_β0.0_N10_testParticle10000.jld2" bw2s dTdt
cc = cor(bw2s,abs.(dTdt).^(2/3))
p1 = plot(bw2s, abs.(dTdt).^(2/3), xlabel = L"B_w^2/B_0^2", ylabel = L"(dT/dt)^{2/3}~~[\Omega_i m_i v_A^2]",
	title = L"\omega_1/\Omega_i="*"$(0.15)",
	xlims = (0, maximum(bw2s)),
	legend = false, grid = false, framestyle = :box, #yscale = :log10,
	linewidth = 1., color = :black, dpi=1200, size = (550, 300),
	annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left)),
	left_margin = 2mm, right_margin = 0mm,
)
annotate!((0.45, 0.4), text("Corr"*L"(B_w^2,\,Q^{2/3})="*"$(round(cc,digits=3))", 10, :top, :left))
figid += 1
@load "data/dTdt_ω1_bw20.15_tanα5.0_β0.0_N10_testParticle10000.jld2" ω1s dTdt
cc = cor(ω1s,dTdt)
p2 = plot(ω1s, dTdt, xlabel = L"\omega_1/\Omega_i", ylabel = L"dT/dt~~[\Omega_i m_i v_A^2]",
	title = L"B_w^2/B_0^2="*"$(0.15)",
	xlims = (0, maximum(ω1s)),
	legend = false, grid = false, framestyle = :box, #yscale = :log10,
	linewidth = 1., color = :black, dpi=1200, size = (550, 300),
	annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left)),
)
annotate!((0.5, 0.4), text("Corr"*L"(\omega_1,\,Q)="*"$(round(cc,digits=3))", 10, :top, :left))
figid += 1
@load "data/dTdt_v_ω0.25_bw2_0.15_tanα5.0_β0.0_N10_testParticle10000.jld2" v_drifts dTdt
cc = cor(v_drifts,abs.(dTdt).^(1/3))
p3 = plot(v_drifts, abs.(dTdt).^(1/3), xlabel = L"v_{z0}/v_A", ylabel = L"(dT/dt)^{1/3}~~[\Omega_i m_i v_A^2]^{1/3}",
	title = L"\omega_1/\Omega_i="*"$(0.25), "*L"B_w^2/B_0^2="*"$(0.15)",
	xlims = (minimum(v_drifts), maximum(v_drifts)),
	legend = false, grid = false, framestyle = :box, #yscale = :log10,
	linewidth = 1., color = :black, dpi=1200, size = (550, 300),
	annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left)),
)
annotate!((0.45, 0.7), text("Corr"*L"(v_{z0},\,Q^{1/3})="*"$(round(cc,digits=3))", 10, :top, :left))
figid += 1
@load "data/dTdt_tanα_bw20.15_ω0.2_β0.0_N10_testParticle10000.jld2" tanαs dTdt
p4 = plot(tanαs, dTdt, xlabel = L"\tan\alpha", ylabel = L"dT/dt~~[\Omega_i m_i v_A^2]",
	title = L"\omega_1/\Omega_i="*"$(0.2), "*L"B_w^2/B_0^2="*"$(0.15)",
	xlims = (minimum(tanαs), 20),
	legend = false, grid = false, framestyle = :box, #yscale = :log10,
	linewidth = 1., color = :black, dpi=1200, size = (550, 300),
	annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left)),
	left_margin = 2mm, right_margin = 0mm,
)


plot(p1,p2,p3,p4,
layout = (2,2),
dpi = 1200,
size = (850, 600),
)
savefig("figure/dTdt_allParams_testParticle10000.png")

##############################################################
# 10. Q in Bw2-ω1 space
###############################################################
#=
using Plots
using Plots.PlotMeasures
rules = [waveSpec1_rule, waveSpec2_rule, waveSpec3_rule, waveSpec4_rule,
	waveSpec5_rule, waveSpec6_rule, waveSpec7_rule, waveSpec8_rule,
	waveSpec9_rule, waveSpec10_rule, waveSpec11_rule, waveSpec12_rule,
	waveSpec13_rule, waveSpec14_rule, waveSpec15_rule, waveSpec16_rule,
	waveSpec17_rule, waveSpec18_rule, waveSpec19_rule, waveSpec20_rule,
	waveSpec21_rule, waveSpec22_rule, waveSpec23_rule, waveSpec24_rule,
	waveSpec25_rule, waveSpec26_rule, waveSpec27_rule, waveSpec28_rule,
	waveSpec29_rule, waveSpec30_rule]

vz0 = -0.1
ω1 = 0.1
tanα = 5.0
bw2 = 0.1
β = 0.0 #vth^2/VA^2
# 初始速度麦氏分布 vth=sqrt(2T/m)
v0 = [sqrt(β/2) .* randn(3) .+ [0.0, 0.0, vz0] for _ in 1:1] # 初始速度
Δt = 2pi/250
T = 500
Nϕ = 1e4
ts = 0:Δt:T
N_2pi = findfirst(ts .>= 2pi)

# histogram of magnetic moment

Nk = 10
rule = rules[Nk]

bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz

u0s = [[2pi*rand(Nk)..., v0i...] # ψ vx vy vz
	   for _ in 1:Nϕ for v0i in v0] # ψ vx vy vz
ds_spec = CoupledODEs(rule, u0s[1], p0; diffeq)
systems = [deepcopy(ds_spec) for _ in 1:(Threads.nthreads()-1)]
pushfirst!(systems, ds_spec)

bw2s = range(0., 0.25, length=25)
ω1s = range(0.005, 0.25, length=25)
dTdt = zeros(length(bw2s), length(ω1s))

@info "Start calculating dTdt in (bw2, ω1) space..., tanα=$(tanα), β=$(β), N=$(Nk), vz0=$(vz0)"
Threads.@threads for i in eachindex(bw2s)
	Threads.@threads for j in eachindex(ω1s)
		local bw2 = bw2s[i]
		local ω1 = ω1s[j]
		local system = systems[Threads.threadid()]
		local bks, kx_ks, kz_ks = waveSpec_Lu2009(bw2, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
		local param = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz	
		set_parameters!(system, param)
		local pds = ParallelDynamicalSystem(system, u0s)
		local vs = zeros(length(ts), length(u0s), 3) # time values of velocity
		for ti in eachindex(ts)
			local X = current_states(pds)
			local X = reduce(hcat, X)'
			vs[ti, :, :] = X[:, (Nk+1):(Nk+3)]
			step!(pds, Δt, true)
		end
		local v_mean = dropdims(mean(vs, dims = 2), dims = 2) # vx, vy, vz
		local temp = vz0^2 .- sum(abs2, v_mean, dims = 2)
		local lrs, slopes = linear_regions(ts[N_2pi:end], temp[N_2pi:end], dxi=Int(round(5pi/Δt)), tol=0.8)
		dTdt[i, j] = slopes[1]
		@info("Finished bw2i=$(i), ω1i=$(j)")
	end
end
@save "data/heating/heatingRate/dTdt/dTdt_bw2_ω1_tanα$(tanα)_β$(β)_N$(Nk)_v0_$(vz0)_testParticle10000.jld2" bw2s ω1s dTdt tanα β Nk vz0
=#
######################### 用v3归一化一下 ##########################
using Plots
using Plots.PlotMeasures
cmin = 0.00
cmax = 0.015

figid = 1
@load "data/dTdt_bw2_ω1_tanα5.0_β0.0_N10_v0_-1.2_testParticle10000.jld2" bw2s ω1s dTdt tanα β Nk vz0
p1 = heatmap(ω1s, bw2s, dTdt/abs(vz0^3), xlabel = L"\omega_1/\Omega_i", ylabel = L"B_w^2/B_0^2",
	title = "\n"*L"v_{z0}="*"$(round(vz0,digits=1))"*L"v_A",
	xlims = (0, 0.25), ylims = (0,0.25),
	colorbar = false, aspect_ratio = 1,
	legend = false, grid = false, framestyle = :box,
	color = :rainbow, clims = (cmin, cmax),
	top_margin = 0mm, bottom_margin = 0mm,
	annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left, :white)))
figid += 1
@load "data/dTdt_bw2_ω1_tanα5.0_β0.0_N10_v0_-1.0_testParticle10000.jld2" bw2s ω1s dTdt tanα β Nk vz0
p2 = heatmap(ω1s, bw2s, dTdt/abs(vz0^3), xlabel = L"\omega_1/\Omega_i", ylabel = L"B_w^2/B_0^2",
	title = "\n"*L"v_{z0}="*"$(round(vz0,digits=1))"*L"v_A",
	xlims = (0, 0.25), ylims = (0,0.25), 
	colorbar = false, aspect_ratio = 1,
	legend = false, grid = false, framestyle = :box,
	color = :rainbow, clims = (cmin, cmax),
	top_margin = 0mm, bottom_margin = 0mm,
	annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left, :white)))
figid += 1
@load "data/dTdt_bw2_ω1_tanα5.0_β0.0_N10_v0_-0.5_testParticle10000.jld2" bw2s ω1s dTdt tanα β Nk vz0
p3 = heatmap(ω1s, bw2s, dTdt/abs(vz0^3), xlabel = L"\omega_1/\Omega_i", ylabel = L"B_w^2/B_0^2",
	title = "\n"*L"v_{z0}="*"$(round(vz0,digits=1))"*L"v_A",
	xlims = (0, 0.25), ylims = (0,0.25), 
	colorbar = false, aspect_ratio = 1, 
	legend = false, grid = false, framestyle = :box,
	color = :rainbow, clims = (cmin, cmax),
	top_margin = 0mm, bottom_margin = 0mm,
	annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left, :white)))
figid += 1
@load "data/dTdt_bw2_ω1_tanα5.0_β0.0_N10_v0_-0.1_testParticle10000.jld2" bw2s ω1s dTdt tanα β Nk vz0
p4 = heatmap(ω1s, bw2s, dTdt/abs(vz0^3), xlabel = L"\omega_1/\Omega_i", ylabel = L"B_w^2/B_0^2",
	title = "\n"*L"v_{z0}="*"$(round(vz0,digits=1))"*L"v_A",
	xlims = (0, 0.25), ylims = (0,0.25), 
	colorbar = false, aspect_ratio = 1,
	legend = false, grid = false, framestyle = :box,
	color = :rainbow, clims = (cmin, cmax),
	top_margin = 0mm, bottom_margin = 0mm,
	annotation = ((0.02, 0.98), text(figIds[figid], 12, :top, :left, :white)))

cbx = [0.,1.]
cby = range(cmin, cmax, length=100)
cbz = repeat(cby, outer = (1,length(cbx)))
cb3 = heatmap(cbx, cby, cbz,
    color=:rainbow, grid = false, title = L"Q/\tilde{v}^3~[\Omega_i m_i v_A^2]",
    framestyle = :box, legend=false, colorbar = false, clims = (cmin, cmax),
    xlims = (0, 1.),ylims = (cmin, cmax),
    yticks = [], xticks=[],
    top_margin = -5mm, bottom_margin = 0mm,
    left_margin = 0mm, right_margin = 5mm,)
cb3_2 = twinx(cb3)
yticks = [0.00, 0.005, 0.01, 0.015]
heatmap!(cb3_2,xlims = (0, 1.),ylims = (cmin, cmax),
	color = :transparent,
	ticks = (yticks),
)
for (i,they) in enumerate(yticks)
    plot!(cb3, cbx, [they,they], color = :black, linewidth = 1.5)
end

l = @layout [grid(2, 2) a{0.025w}]
plot(p1,p2,p3,p4,cb3, layout=l,
dpi = 1200,
size = (850, 800),
)
savefig("figure/dTdt_bw2_ω1_v0s_tanα$(tanα)_β$(β)_N$(Nk)_v3norm_testParticle10000.png")

##############################################################
# 11. Model Q in Bw2-ω1 space for tanα=5
###############################################################
function dTdtModel(bw2, ω1, vz0)
	return 1. * abs(vz0^3) * bw2.^(3/2) .* ω1
end
cmin = 0.00
cmax = 0.015
ω1s = range(0.0025, 0.25, length=100)
bw2s = range(0.0025, 0.25, length=100)
XX = repeat(ω1s', outer=(length(bw2s),1))
YY = repeat(bw2s, outer=(1,length(ω1s)))
ZZ = dTdtModel(YY, XX, -1.0)
p_model = heatmap(ω1s, bw2s, ZZ, xlabel = L"\omega_1/\Omega_i", ylabel = L"B_w^2/B_0^2",
	title = L"Q=(\Omega_i m_i v_A^2)\tilde{v}^{3}{\tilde{B}_w^{3}}\tilde{\omega}_1",
	aspect_ratio = 1,
	xlims = (0, 0.25), ylims = (0,0.25), clims = (cmin, cmax),
	colorbar = true, colorbar_title = "\n\n"*L"Q/\tilde{v}^{3}~~[\Omega_i m_i v_A^2]",
	legend = false, grid = false, framestyle = :box,
	color = :rainbow, dpi=1200, size = (550, 400),
	)
savefig("figure/dTdtModel_bw2_ω1_tanα$(5).png")