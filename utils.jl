# 考虑波谱而不是单色波，只做到验证判断阈值的方法可行，不继续深入
using ChaosTools
using StatsBase
using JLD2
using LaTeXStrings
using Statistics, LinearAlgebra
using CurveFit
using FractalDimensions
using DynamicalSystems
using OrdinaryDiffEq: Vern9 # accessing the ODE solvers
diffeq = (alg = Vern9(), abstol = 1e-9, reltol = 1e-9)
# 计算图9-10 1e-9，其他图1e-12

function b_wave(ψks, p)
    Nk = length(ψks)
    Bks = p[1:Nk] # 波动磁场幅度
    kx_ks = p[Nk+1:2Nk] # 波数kx
    kz_ks = p[2Nk+1:3Nk] # 波数kz
    # αks = atan.(kx_ks, kz_ks)
    # bxs = -Bks .* cos.(αks) .* sin.(ψks)
    # bys = Bks .* cos.(ψks)
    # bzs = Bks .* sin.(αks) .* sin.(ψks)
    # bx = sum(bxs)
    # by = sum(bys)
    # bz = sum(bzs)
    bx = 0.
    by = 0.
    bz = 0.
    for i in 1:Nk
        αk = atan(kx_ks[i], kz_ks[i])
        bx += -Bks[i] * cos(αk) * sin(ψks[i])
        by += Bks[i] * cos(ψks[i])
        bz += Bks[i] * sin(αk) * sin(ψks[i])
    end
    bw = [bx, by, bz]
end

function lb_wave(ψks, p)
    # 计算∇B=∑kdBk/dψk
    # 这样 lb⋅x=(x⋅∇)B, 注意列向量x需要放到右边
    # the Frobenius norm of lb ||∇B||_F = \sqrt(tr(A'A)) 表示单位空间尺度磁场的变化
    # 垂直方向单位空间尺度的磁场变化是||(∇B)_perp||_F
    Nk = length(ψks)
    Bks = p[1:Nk] # 波动磁场幅度
    kx_ks = p[Nk+1:2Nk] # 波数kx
    kz_ks = p[2Nk+1:3Nk] # 波数kz
    αs = atan.(kx_ks, kz_ks)
    dbdψ = zeros(3,Nk) # 每一行对应一个ψk的偏导数
    dbdψ[1,:] = -Bks .* cos.(αs) .* cos.(ψks)
    dbdψ[2,:] = -Bks .* sin.(ψks)
    dbdψ[3,:] = Bks .* sin.(αs) .* cos.(ψks)
    K = [kx_ks zeros(Nk) kz_ks] # Nk x 3
    lb = dbdψ * K # 3 x 3
end

function flcr_wave(ψks, p)
    # 计算曲率半径 field line curvature radius
    bw = b_wave(ψks, p)
    b = bw + [0., 0., 1.] # 总磁场
    lb = lb_wave(ψks, p)
    blb = lb * b
    rc = norm(b)^2 / norm(blb) # 曲率半径
end


# function waveSpec_rule!(du, u, p, t)
#     # u: [ψ, vx, vy, vz]
#     # Nk = Int(p[1]) # 波数个数
#     # Bks = p[(1+1):(1+Nk)] # 波动磁场幅度
#     # kx_ks = p[(1+Nk+1):(1+2Nk)] # 波数kx
#     # kz_ks = p[(1+2Nk+1):(1+3Nk)] # 波数kz
#     Bks = p[1] # 波动磁场幅度
#     kx_ks = p[2] # 波数kx
#     kz_ks = p[3] # 波数kz
#     Nk = length(Bks) # 波数个数
#     αks = atan.(kx_ks, kz_ks)
#     # bw = b_wave(u[1:Nk], p)
#     bx = sum(-Bks .* cos.(αks) .* sin.(u[1:Nk]))
#     by = sum(Bks .* cos.(u[1:Nk]))
#     bz = 1 .+ sum(Bks .* sin.(αks) .* sin.(u[1:Nk]))
#     for i in 1:Nk
#         du[i] = kx_ks[i]*u[Nk+1] + kz_ks[i]*u[Nk+3]
#     end
#     du[Nk+1] = u[Nk+2]*bz - u[Nk+3]*by
#     du[Nk+2] = u[Nk+3]*bx - u[Nk+1]*bz
#     du[Nk+3] = u[Nk+1]*by - u[Nk+2]*bx
#     return nothing
# end

function waveSpec_Lu2009(bw2, tanα, ω1, Nk)
    # bw2: 波动磁场的振幅平方
    # tanα: 波数kz/kx
    # ω1: 最低频率
    # Nk: 波模个数
    ω_range = 0.08 # 频率范围
    q = 1.667 # 振幅衰减指数

    bks2 = zeros(Nk)
    kz_ks = zeros(Nk)
    kx_ks = zeros(Nk)
    if Nk==1
        bks2[1] = bw2 # 只有一个波模时，振幅平方等于bw2
        kz_ks[1] = ω1 # 频率等于ω1
        kx_ks[1] = kz_ks[1] * tanα # kx = kz * tanα
        return sqrt.(bks2), kx_ks, kz_ks # 返回振幅、kx和kz
    end
    for k in 1:Nk
        ωk = ω1 + (k-1) * ω_range / (Nk-1)
        kz_ks[k] = ωk
        kx_ks[k] = kz_ks[k]* tanα
        bks2[k] = (ωk/ω1)^(-q) # bk^2/b1^2
    end
    bks2_factor = bw2 / sum(bks2) # 归一化因子
    bks2 = bks2_factor * bks2 # 振幅平方
    bks = sqrt.(bks2) # 振幅

    return bks, kx_ks, kz_ks
end

function peff(ψ, p)
    lb = lb_wave(ψ, p)
    lb_perp = lb[:,1:2]
    bw = b_wave(ψ, p)
    b = bw + [0., 0., 1.] # 总磁场
    Peff = norm(b)^3 * norm(lb) / norm(lb*b) / norm(lb_perp)
end

figIds = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)", "(i)", "(j)",
            "(k)", "(l)", "(m)", "(n)", "(o)", "(p)", "(q)", "(r)", "(s)"]

################### ds rules ###################
# function waveSpec_rule(u,p,t,Nk)
#     Bks = p[1:Nk] # 波动磁场幅度
#     kx_ks = p[Nk+1:2Nk] # 波数kx
#     kz_ks = p[2Nk+1:3Nk] # 波数kz
#     # αks = atan.(kx_ks, kz_ks)
#     # bx = sum(-Bks .* cos.(αks) .* sin.(u[1:Nk]))
#     # by = sum(Bks .* cos.(u[1:Nk]))
#     # bz = 1 .+ sum(Bks .* sin.(αks) .* sin.(u[1:Nk]))
#     bx = 0.
#     by = 0.
#     bz = 0.
#     for i in 1:Nk
#         αk = atan(kx_ks[i], kz_ks[i])
#         bx += -Bks[i] * cos(αk) * sin(u[i])
#         by += Bks[i] * cos(u[i])
#         bz += Bks[i] * sin(αk) * sin(u[i])
#     end
#     du = zeros(Nk+3)
#     for i in 1:Nk
#         du[i] = kx_ks[i]*u[Nk+1] + kz_ks[i]*u[Nk+3]
#     end
#     du[Nk+1] = u[Nk+2]*bz - u[Nk+3]*by
#     du[Nk+2] = u[Nk+3]*bx - u[Nk+1]*bz
#     du[Nk+3] = u[Nk+1]*by - u[Nk+2]*bx
#     return SVector(du...)
# end

# 写出N=1-30的
function waveSpec1_rule(u,p,t)
    Bw = p[1]; kx = p[2]; kz = p[3]
    α = atan(kx, kz)
    du1 = kx*u[2] + kz*u[4]
    du2 = u[3]*(1+Bw*sin(α)*sin(u[1]))- Bw*u[4]*cos(u[1])
    du3 = - u[2]*(1+Bw*sin(α)*sin(u[1]))- Bw*u[4]*sin(u[1])*cos(α)
    du4 = Bw*cos(u[1])*u[2]+Bw*u[3]*sin(u[1])*cos(α)
    return SVector(du1, du2, du3, du4)
end

# 不能把参数写成向量的形式，否则会速度很慢
# 输出也不行，必须du1，du2这样列出来
# B可以先集中算，不影响速度
function waveSpec2_rule(u,p,t)
    Nk = 2 
    # B1 = p[1]; B2 = p[2]
    # kx1 = p[3]; kx2 = p[4]
    # kz1 = p[5]; kz2 = p[6]
    # α1 = atan(kx1, kz1); α2 = atan(kx2, kz2);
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
    du3 = u[Nk+2]*bz - u[Nk+3]*by
    du4 = u[Nk+3]*bx - u[Nk+1]*bz
    du5 = u[Nk+1]*by - u[Nk+2]*bx
    # # vx
    # du3 = u[Nk+2]*(1+B1*sin(α1)*sin(u[1])+B2*sin(α2)*sin(u[2])) -
    #  u[Nk+3]*(B1*cos(u[1])+B2*cos(u[2]))
    # # vy
    # du4 = -u[Nk+1]*(1+B1*sin(α1)*sin(u[1])+B2*sin(α2)*sin(u[2])) -
    #  u[Nk+3]*(B1*sin(u[1])*cos(α1)+B2*sin(u[2])*cos(α2))
    # # vz
    # du5 = u[Nk+1]* (B1*cos(u[1])+B2*cos(u[2])) +
    #  u[Nk+2]*(B1*sin(u[1])*cos(α1)+B2*sin(u[2])*cos(α2))
    return SVector(du1, du2, du3, du4, du5)
end

function waveSpec3_rule(u,p,t)
    Nk = 3 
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
    du4 = u[Nk+2]*bz - u[Nk+3]*by
    du5 = u[Nk+3]*bx - u[Nk+1]*bz
    du6 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6)
end

function waveSpec4_rule(u,p,t)
    Nk = 4 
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
    du5 = u[Nk+2]*bz - u[Nk+3]*by
    du6 = u[Nk+3]*bx - u[Nk+1]*bz
    du7 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6, du7)
end

function waveSpec5_rule(u,p,t)
    Nk = 5 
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
    du6 = u[Nk+2]*bz - u[Nk+3]*by
    du7 = u[Nk+3]*bx - u[Nk+1]*bz
    du8 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6, du7, du8)
end

function waveSpec6_rule(u,p,t)
    Nk = 6 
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
    du7 = u[Nk+2]*bz - u[Nk+3]*by
    du8 = u[Nk+3]*bx - u[Nk+1]*bz
    du9 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6, du7, du8, du9)
end

function waveSpec7_rule(u,p,t)
    Nk = 7 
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
    du8 = u[Nk+2]*bz - u[Nk+3]*by
    du9 = u[Nk+3]*bx - u[Nk+1]*bz
    du10 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6, du7, du8, du9, du10)
end

function waveSpec8_rule(u,p,t)
    Nk = 8 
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
    du9 = u[Nk+2]*bz - u[Nk+3]*by
    du10 = u[Nk+3]*bx - u[Nk+1]*bz
    du11 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6, du7, du8, du9, du10, du11)
end

function waveSpec9_rule(u,p,t)
    Nk = 9 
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
    du10 = u[Nk+2]*bz - u[Nk+3]*by
    du11 = u[Nk+3]*bx - u[Nk+1]*bz
    du12 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6, du7, du8, du9, du10, du11, du12)
end

function waveSpec10_rule(u,p,t)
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
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12, du13)
end

function waveSpec11_rule(u,p,t)
    Nk = 11 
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = u[Nk+2]*bz - u[Nk+3]*by
    du13 = u[Nk+3]*bx - u[Nk+1]*bz
    du14 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12, du13, du14)
end

function waveSpec12_rule(u,p,t)
    Nk = 12 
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = u[Nk+2]*bz - u[Nk+3]*by
    du14 = u[Nk+3]*bx - u[Nk+1]*bz
    du15 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12, du13, du14, du15)
end

function waveSpec13_rule(u,p,t)
    Nk = 13 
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = u[Nk+2]*bz - u[Nk+3]*by
    du15 = u[Nk+3]*bx - u[Nk+1]*bz
    du16 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12, du13, du14, du15, du16)
end

function waveSpec14_rule(u,p,t)
    Nk = 14 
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = u[Nk+2]*bz - u[Nk+3]*by
    du16 = u[Nk+3]*bx - u[Nk+1]*bz
    du17 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12, du13, du14, du15, du16, du17)
end

function waveSpec15_rule(u,p,t)
    Nk = 15 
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = u[Nk+2]*bz - u[Nk+3]*by
    du17 = u[Nk+3]*bx - u[Nk+1]*bz
    du18 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12, du13, du14, du15, du16, du17, du18)
end

function waveSpec16_rule(u,p,t)
    Nk = 16 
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = u[Nk+2]*bz - u[Nk+3]*by
    du18 = u[Nk+3]*bx - u[Nk+1]*bz
    du19 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12, du13, du14, du15, du16, du17, du18, du19)
end

function waveSpec17_rule(u,p,t)
    Nk = 17 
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = u[Nk+2]*bz - u[Nk+3]*by
    du19 = u[Nk+3]*bx - u[Nk+1]*bz
    du20 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12, du13, du14, du15, du16, du17, du18, du19, du20)
end

function waveSpec18_rule(u,p,t)
    Nk = 18 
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = p[Nk+18]*u[Nk+1] + p[2Nk+18]*u[Nk+3]
    du19 = u[Nk+2]*bz - u[Nk+3]*by
    du20 = u[Nk+3]*bx - u[Nk+1]*bz
    du21 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12, du13, du14, du15, du16, du17, du18, du19, du20, du21)
end

function waveSpec19_rule(u,p,t)
    Nk = 19 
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = p[Nk+18]*u[Nk+1] + p[2Nk+18]*u[Nk+3]
    du19 = p[Nk+19]*u[Nk+1] + p[2Nk+19]*u[Nk+3]
    du20 = u[Nk+2]*bz - u[Nk+3]*by
    du21 = u[Nk+3]*bx - u[Nk+1]*bz
    du22 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12, du13, du14, du15, du16, du17, du18, du19, du20, du21, du22)
end

function waveSpec20_rule(u,p,t)
    Nk = 20 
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = p[Nk+18]*u[Nk+1] + p[2Nk+18]*u[Nk+3]
    du19 = p[Nk+19]*u[Nk+1] + p[2Nk+19]*u[Nk+3]
    du20 = p[Nk+20]*u[Nk+1] + p[2Nk+20]*u[Nk+3]
    du21 = u[Nk+2]*bz - u[Nk+3]*by
    du22 = u[Nk+3]*bx - u[Nk+1]*bz
    du23 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12, du13, du14, du15, du16, du17, du18, du19, du20, du21, du22, du23)
end

function waveSpec21_rule(u,p,t)
    Nk = 21 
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = p[Nk+18]*u[Nk+1] + p[2Nk+18]*u[Nk+3]
    du19 = p[Nk+19]*u[Nk+1] + p[2Nk+19]*u[Nk+3]
    du20 = p[Nk+20]*u[Nk+1] + p[2Nk+20]*u[Nk+3]
    du21 = p[Nk+21]*u[Nk+1] + p[2Nk+21]*u[Nk+3]
    du22 = u[Nk+2]*bz - u[Nk+3]*by
    du23 = u[Nk+3]*bx - u[Nk+1]*bz
    du24 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12
    , du13, du14, du15, du16, du17, du18, du19, du20, du21, du22, du23, du24)
end

function waveSpec22_rule(u,p,t)
    Nk = 22 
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = p[Nk+18]*u[Nk+1] + p[2Nk+18]*u[Nk+3]
    du19 = p[Nk+19]*u[Nk+1] + p[2Nk+19]*u[Nk+3]
    du20 = p[Nk+20]*u[Nk+1] + p[2Nk+20]*u[Nk+3]
    du21 = p[Nk+21]*u[Nk+1] + p[2Nk+21]*u[Nk+3]
    du22 = p[Nk+22]*u[Nk+1] + p[2Nk+22]*u[Nk+3]
    du23 = u[Nk+2]*bz - u[Nk+3]*by
    du24 = u[Nk+3]*bx - u[Nk+1]*bz
    du25 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12
    , du13, du14, du15, du16, du17
    , du18, du19, du20, du21, du22, du23, du24, du25)
end

function waveSpec23_rule(u,p,t)
    Nk = 23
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = p[Nk+18]*u[Nk+1] + p[2Nk+18]*u[Nk+3]
    du19 = p[Nk+19]*u[Nk+1] + p[2Nk+19]*u[Nk+3]
    du20 = p[Nk+20]*u[Nk+1] + p[2Nk+20]*u[Nk+3]
    du21 = p[Nk+21]*u[Nk+1] + p[2Nk+21]*u[Nk+3]
    du22 = p[Nk+22]*u[Nk+1] + p[2Nk+22]*u[Nk+3]
    du23 = p[Nk+23]*u[Nk+1] + p[2Nk+23]*u[Nk+3]
    du24 = u[Nk+2]*bz - u[Nk+3]*by
    du25 = u[Nk+3]*bx - u[Nk+1]*bz
    du26 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12
    , du13, du14, du15, du16, du17
    , du18, du19, du20, du21, du22, du23, du24, du25, du26)
end

function waveSpec24_rule(u,p,t)
    Nk = 24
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = p[Nk+18]*u[Nk+1] + p[2Nk+18]*u[Nk+3]
    du19 = p[Nk+19]*u[Nk+1] + p[2Nk+19]*u[Nk+3]
    du20 = p[Nk+20]*u[Nk+1] + p[2Nk+20]*u[Nk+3]
    du21 = p[Nk+21]*u[Nk+1] + p[2Nk+21]*u[Nk+3]
    du22 = p[Nk+22]*u[Nk+1] + p[2Nk+22]*u[Nk+3]
    du23 = p[Nk+23]*u[Nk+1] + p[2Nk+23]*u[Nk+3]
    du24 = p[Nk+24]*u[Nk+1] + p[2Nk+24]*u[Nk+3]
    du25 = u[Nk+2]*bz - u[Nk+3]*by
    du26 = u[Nk+3]*bx - u[Nk+1]*bz
    du27 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12
    , du13, du14, du15, du16, du17
    , du18, du19, du20, du21, du22
    , du23, du24, du25, du26, du27)
end

function waveSpec25_rule(u,p,t)
    Nk = 25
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = p[Nk+18]*u[Nk+1] + p[2Nk+18]*u[Nk+3]
    du19 = p[Nk+19]*u[Nk+1] + p[2Nk+19]*u[Nk+3]
    du20 = p[Nk+20]*u[Nk+1] + p[2Nk+20]*u[Nk+3]
    du21 = p[Nk+21]*u[Nk+1] + p[2Nk+21]*u[Nk+3]
    du22 = p[Nk+22]*u[Nk+1] + p[2Nk+22]*u[Nk+3]
    du23 = p[Nk+23]*u[Nk+1] + p[2Nk+23]*u[Nk+3]
    du24 = p[Nk+24]*u[Nk+1] + p[2Nk+24]*u[Nk+3]
    du25 = p[Nk+25]*u[Nk+1] + p[2Nk+25]*u[Nk+3]
    du26 = u[Nk+2]*bz - u[Nk+3]*by
    du27 = u[Nk+3]*bx - u[Nk+1]*bz
    du28 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12
    , du13, du14, du15, du16, du17
    , du18, du19, du20, du21, du22
    , du23, du24, du25, du26, du27
    , du28)
end

function waveSpec26_rule(u,p,t)
    Nk = 26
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = p[Nk+18]*u[Nk+1] + p[2Nk+18]*u[Nk+3]
    du19 = p[Nk+19]*u[Nk+1] + p[2Nk+19]*u[Nk+3]
    du20 = p[Nk+20]*u[Nk+1] + p[2Nk+20]*u[Nk+3]
    du21 = p[Nk+21]*u[Nk+1] + p[2Nk+21]*u[Nk+3]
    du22 = p[Nk+22]*u[Nk+1] + p[2Nk+22]*u[Nk+3]
    du23 = p[Nk+23]*u[Nk+1] + p[2Nk+23]*u[Nk+3]
    du24 = p[Nk+24]*u[Nk+1] + p[2Nk+24]*u[Nk+3]
    du25 = p[Nk+25]*u[Nk+1] + p[2Nk+25]*u[Nk+3]
    du26 = p[Nk+26]*u[Nk+1] + p[2Nk+26]*u[Nk+3]
    du27 = u[Nk+2]*bz - u[Nk+3]*by
    du28 = u[Nk+3]*bx - u[Nk+1]*bz
    du29 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12
    , du13, du14, du15, du16, du17
    , du18, du19, du20, du21, du22
    , du23, du24, du25, du26, du27
    , du28, du29)
end

function waveSpec27_rule(u,p,t)
    Nk = 27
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = p[Nk+18]*u[Nk+1] + p[2Nk+18]*u[Nk+3]
    du19 = p[Nk+19]*u[Nk+1] + p[2Nk+19]*u[Nk+3]
    du20 = p[Nk+20]*u[Nk+1] + p[2Nk+20]*u[Nk+3]
    du21 = p[Nk+21]*u[Nk+1] + p[2Nk+21]*u[Nk+3]
    du22 = p[Nk+22]*u[Nk+1] + p[2Nk+22]*u[Nk+3]
    du23 = p[Nk+23]*u[Nk+1] + p[2Nk+23]*u[Nk+3]
    du24 = p[Nk+24]*u[Nk+1] + p[2Nk+24]*u[Nk+3]
    du25 = p[Nk+25]*u[Nk+1] + p[2Nk+25]*u[Nk+3]
    du26 = p[Nk+26]*u[Nk+1] + p[2Nk+26]*u[Nk+3]
    du27 = p[Nk+27]*u[Nk+1] + p[2Nk+27]*u[Nk+3]
    du28 = u[Nk+2]*bz - u[Nk+3]*by
    du29 = u[Nk+3]*bx - u[Nk+1]*bz
    du30 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12
    , du13, du14, du15, du16, du17
    , du18, du19, du20, du21, du22
    , du23, du24, du25, du26, du27
    , du28, du29, du30)
end


function waveSpec28_rule(u,p,t)
    Nk = 28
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = p[Nk+18]*u[Nk+1] + p[2Nk+18]*u[Nk+3]
    du19 = p[Nk+19]*u[Nk+1] + p[2Nk+19]*u[Nk+3]
    du20 = p[Nk+20]*u[Nk+1] + p[2Nk+20]*u[Nk+3]
    du21 = p[Nk+21]*u[Nk+1] + p[2Nk+21]*u[Nk+3]
    du22 = p[Nk+22]*u[Nk+1] + p[2Nk+22]*u[Nk+3]
    du23 = p[Nk+23]*u[Nk+1] + p[2Nk+23]*u[Nk+3]
    du24 = p[Nk+24]*u[Nk+1] + p[2Nk+24]*u[Nk+3]
    du25 = p[Nk+25]*u[Nk+1] + p[2Nk+25]*u[Nk+3]
    du26 = p[Nk+26]*u[Nk+1] + p[2Nk+26]*u[Nk+3]
    du27 = p[Nk+27]*u[Nk+1] + p[2Nk+27]*u[Nk+3]
    du28 = p[Nk+28]*u[Nk+1] + p[2Nk+28]*u[Nk+3]
    du29 = u[Nk+2]*bz - u[Nk+3]*by
    du30 = u[Nk+3]*bx - u[Nk+1]*bz
    du31 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12
    , du13, du14, du15, du16, du17
    , du18, du19, du20, du21, du22
    , du23, du24, du25, du26, du27
    , du28, du29, du30, du31)
end

function waveSpec29_rule(u,p,t)
    Nk = 29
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = p[Nk+18]*u[Nk+1] + p[2Nk+18]*u[Nk+3]
    du19 = p[Nk+19]*u[Nk+1] + p[2Nk+19]*u[Nk+3]
    du20 = p[Nk+20]*u[Nk+1] + p[2Nk+20]*u[Nk+3]
    du21 = p[Nk+21]*u[Nk+1] + p[2Nk+21]*u[Nk+3]
    du22 = p[Nk+22]*u[Nk+1] + p[2Nk+22]*u[Nk+3]
    du23 = p[Nk+23]*u[Nk+1] + p[2Nk+23]*u[Nk+3]
    du24 = p[Nk+24]*u[Nk+1] + p[2Nk+24]*u[Nk+3]
    du25 = p[Nk+25]*u[Nk+1] + p[2Nk+25]*u[Nk+3]
    du26 = p[Nk+26]*u[Nk+1] + p[2Nk+26]*u[Nk+3]
    du27 = p[Nk+27]*u[Nk+1] + p[2Nk+27]*u[Nk+3]
    du28 = p[Nk+28]*u[Nk+1] + p[2Nk+28]*u[Nk+3]
    du29 = p[Nk+29]*u[Nk+1] + p[2Nk+29]*u[Nk+3]
    du30 = u[Nk+2]*bz - u[Nk+3]*by
    du31 = u[Nk+3]*bx - u[Nk+1]*bz
    du32 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12
    , du13, du14, du15, du16, du17
    , du18, du19, du20, du21, du22
    , du23, du24, du25, du26, du27
    , du28, du29, du30, du31, du32)
end

function waveSpec30_rule(u,p,t)
    Nk = 30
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
    du11 = p[Nk+11]*u[Nk+1] + p[2Nk+11]*u[Nk+3]
    du12 = p[Nk+12]*u[Nk+1] + p[2Nk+12]*u[Nk+3]
    du13 = p[Nk+13]*u[Nk+1] + p[2Nk+13]*u[Nk+3]
    du14 = p[Nk+14]*u[Nk+1] + p[2Nk+14]*u[Nk+3]
    du15 = p[Nk+15]*u[Nk+1] + p[2Nk+15]*u[Nk+3]
    du16 = p[Nk+16]*u[Nk+1] + p[2Nk+16]*u[Nk+3]
    du17 = p[Nk+17]*u[Nk+1] + p[2Nk+17]*u[Nk+3]
    du18 = p[Nk+18]*u[Nk+1] + p[2Nk+18]*u[Nk+3]
    du19 = p[Nk+19]*u[Nk+1] + p[2Nk+19]*u[Nk+3]
    du20 = p[Nk+20]*u[Nk+1] + p[2Nk+20]*u[Nk+3]
    du21 = p[Nk+21]*u[Nk+1] + p[2Nk+21]*u[Nk+3]
    du22 = p[Nk+22]*u[Nk+1] + p[2Nk+22]*u[Nk+3]
    du23 = p[Nk+23]*u[Nk+1] + p[2Nk+23]*u[Nk+3]
    du24 = p[Nk+24]*u[Nk+1] + p[2Nk+24]*u[Nk+3]
    du25 = p[Nk+25]*u[Nk+1] + p[2Nk+25]*u[Nk+3]
    du26 = p[Nk+26]*u[Nk+1] + p[2Nk+26]*u[Nk+3]
    du27 = p[Nk+27]*u[Nk+1] + p[2Nk+27]*u[Nk+3]
    du28 = p[Nk+28]*u[Nk+1] + p[2Nk+28]*u[Nk+3]
    du29 = p[Nk+29]*u[Nk+1] + p[2Nk+29]*u[Nk+3]
    du30 = p[Nk+30]*u[Nk+1] + p[2Nk+30]*u[Nk+3]
    du31 = u[Nk+2]*bz - u[Nk+3]*by
    du32 = u[Nk+3]*bx - u[Nk+1]*bz
    du33 = u[Nk+1]*by - u[Nk+2]*bx
    return SVector(du1, du2, du3, du4, du5, du6
    , du7, du8, du9, du10, du11, du12
    , du13, du14, du15, du16, du17
    , du18, du19, du20, du21, du22
    , du23, du24, du25, du26, du27
    , du28, du29, du30, du31, du32, du33)
end
###############################################################################
# 1. 验证曲率半径计算正确
# 经过验证，曲率半径计算正确，和之前单色波的程序结果一致
###############################################################################
#=
# 1.1 单色波
using Plots

Nk=1
ω1 = 0.05
tanα = 10. # kx/kz
bks, kx_ks, kz_ks = waveSpec_Lu2009(0.25, tanα, ω1, Nk) # bw2, tanα, ω1, Nk
p0 = [bks, kx_ks, kz_ks] # Parameters bw kx kz

psi = 0.:0.01:2pi
rcs = [flcr_wave([ψ], p0) for ψ in psi]
plot(psi/pi, rcs, xlabel = L"\psi~[\pi]", ylabel = L"R_c",
    title = "Field Line Curvature Radius", legend = false, grid = false, framestyle = :box,
    linewidth = 1., color = :black)
############ 和单色波中的程序对比 ############
r=1;
theta = π
phi = 0
ϕ = 0 # Initial phase
Δt = 2pi/250
T = 2pi*500+Δt # Total time

bw = 0.5 # Base Bw
kx = 0.5 # Base kx
kz = 0.05 # Base kz
k = sqrt(kx^2 + kz^2) # 计算k的模

u0 = [ϕ, r*sin(theta)*cos(phi),
      r*sin(theta)*sin(phi), r*cos(theta),pi/kx,0,pi/kz]# ψ x y z
p0 =  [bw, kx, kz] # Parameters bw kx kz
function cpaw_rule_with_xyz(u,p,t)
    Bw = p[1]; kx = p[2]; kz = p[3]
    α = atan(kx, kz)
    du1 = kx*u[2] + kz*u[4]
    du2 = u[3]*(1+Bw*sin(α)*sin(u[1]))- Bw*u[4]*cos(u[1])
    du3 = - u[2]*(1+Bw*sin(α)*sin(u[1]))- Bw*u[4]*sin(u[1])*cos(α)
    du4 = Bw*cos(u[1])*u[2]+Bw*u[3]*sin(u[1])*cos(α)
    du5 = u[2] #x
    du6 = u[3] #y
    du7 = u[4] #z
    return SVector(du1, du2, du3, du4, du5, du6, du7)
end
cpaw = CoupledODEs(cpaw_rule_with_xyz, u0, p0;diffeq) #L1
step!(cpaw, 0, true) # 先走一段时间，避免暂态过程影响
X_traj, t = trajectory(cpaw, T; Δt = Δt);
X = Matrix(X_traj) # Convert to matrix for easier manipulation

ψs = X[:,1]
rcs_cpaw = [flcr_wave([ψ], [bks, kx_ks, kz_ks]) for ψ in ψs]
bws_cpaw = [b_wave([ψ], [bks, kx_ks, kz_ks]) for ψ in ψs]
bs_cpaw = [b + [0., 0., 1.] for b in bws_cpaw]
bs_cpaw_norm = [norm(b) for b in bs_cpaw]
p1 = plot(t, bs_cpaw_norm, xlabel = "t", ylabel = L"|B|/B_0",
    legend = false, grid = false, framestyle = :box,
    linewidth = 1., color = :black)
p2 = plot(t, rcs_cpaw, xlabel = "t", ylabel = L"R_c",
    legend = false, grid = false, framestyle = :box, yscale = :log10,
    linewidth = 1., color = :black)
plot(p1, p2, layout = (2,1), size = (600,400))


# 1.2 双色波
using Plots
Nk=2
ω1 = 0.25   
tanα =1.
bks, kx_ks, kz_ks = waveSpec_Lu2009(1., tanα, ω1, Nk) # bw2, tanα, ω1, Nk
p0 = [bks, kx_ks, kz_ks] # Parameters bw

psi1 = range(0, 2pi, length=100)
psi2 = range(0, 2pi, length=100)
rcs = zeros(length(psi1), length(psi2))
for i in 1:length(psi1)
    for j in 1:length(psi2)
        rcs[i,j] = flcr_wave([psi1[i], psi2[j]], p0)
    end
end

heatmap(psi1/pi, psi2/pi, rcs', xlabel = L"\psi_1~[\pi]", ylabel = L"\psi_2~[\pi]",
    title = "Field Line Curvature Radius", colorbar_title = L"R_c",
    xlim = (0,2), ylim = (0,2), clim = (6,12),
    norm = :log10, grid = false,
    framestyle = :box, c = :speed, aspect_ratio = 1)

plot(psi1/pi, rcs[:,25], xlabel = L"\psi_1~[\pi]", ylabel = L"R_c",
    title = "Field Line Curvature Radius (ψ_2=0.5π)", legend = false, grid = false, framestyle = :box,
    linewidth = 1., color = :black)


###############################################################################
# 2. 验证rules函数正确
###############################################################################
tanα =1.
Nk = 30
bws2 = range(0., 0.4, length=4); # 波动磁场的振幅
ω1s = 0.1:0.1:0.4; # 频率范围

r=1;
Ntheta=10
theta = range(0., pi, length=Ntheta); # Initial phase
phi = 0
Nϕ = 20
ϕ = range(0., 2*pi, length=Nϕ); # Initial phase
lyapunov_T = 10000
Ttr = 100

ψ0ks = zeros(Nk) # 初相位
ϕks = [ϕ[i].+ψ0ks for i in 1:Nϕ] # 初相位加上ψ0ks
u0s = [[ϕk..., r*sin(thetai)*cos(phi),
r*sin(thetai)*sin(phi), 
r*cos(thetai)] # ψ x y z
for ϕk in ϕks for thetai in theta] # ψ x y z
bks, kx_ks, kz_ks = waveSpec_Lu2009(bws2[3], tanα, ω1s[3], Nk) # bw2, tanα, ω1, Nk
p0 = [bks..., kx_ks..., kz_ks...] # Parameters bw kx kz
ds_spec = CoupledODEs(waveSpec30_rule, u0s[10], p0; diffeq)

X,t = trajectory(ds_spec, lyapunov_T; Δt=0.1)
X = Matrix(X)

v2 = sum(abs2, X[:,Nk+1:Nk+3], dims=2)
=#