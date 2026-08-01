using LinearAlgebra
using Optim
#using Plots
using Roots
using QuadGK
using DelimitedFiles
import GLMakie: Axis, Axis3, Figure, scatter!, linesegments!, save, labelslidergrid!, Label, Box, set_close_to!, LScene, cam3d!, @lift, mesh, lines!
using DataFrames
using Dates
using CSV
using ForwardDiff
function numerical_inverse(f, y_target; x_guess=0.0, tol=1e-10)
    """
    Computes the numerical inverse of a function at a given point.
    
    # Arguments
    - `f`: The function to invert.
    - `y_target`: The target output of the function `f`.
    - `x_guess`: Initial guess for the root-finding process (default: 0.0).
    - `tol`: Tolerance for the root-finding process (default: 1e-6).

    # Returns
    - `x`: The value such that `f(x) ≈ y_target`.
    """
    g(x) = f(x) - y_target
    x = find_zero(g, x_guess; atol=tol)
    return x
end


function angle(a, b)
    return sqrt((a' * b)^2 / (a' * a * b' * b))
end

function calclencables(xs)
    "imput: xs is a matrix of points, cables is a list of lists of two integers"
    lenths = [norm(xs[i+1, :] - xs[i, :]) for i in 1:size(xs, 1)-1]
    return lenths
end

function calcanglecables(xs)
    "imput: xs is a matrix of points, cables is a list of lists of two integers"
    listdif = [xs[i+1, :] - xs[i, :] for i in 1:size(xs)[1]-1]
    angles = [angle(listdif[i+1], listdif[i]) for i in 1:size(xs)[1]-2]
    return angles
end


function calclenfidcables(xs)
    "imput: xs is a matrix of points, cables is a list of lists of two integers"
    lenths = [norm(xs[i-1, :] - xs[i+1, :]) for i in 2:size(xs)[1]-1]
    return lenths
end
"""
function initializeThread_sin(n,A,w,ϕ)
    p0 = Float64[]
    #calc arc length
    push!(p0, 0.0)  # Start point
    f(s) = sqrt(1 + A^2*(pi*w)^2*cos(pi*w*s+ϕ)^2)
    len=(quadgk(f, 0, 1/w)[1])/2
    N = (n-3)/2
    for j in 1:2
        k = (j == 2) ? 1 : 0
        for i in 2+(j-1)*((n-3)/2+1):2+(j-1)*((n-3)/2+1 )+ N-k
            s(t)= quadgk(f, 0, t)[1]
            x_inverse = numerical_inverse(s, len*(i-1)/(N+1), x_guess=0.1)
            push!(p0, x_inverse)
            push!(p0, 0)
            push!(p0, A * sin( pi*w * x_inverse +ϕ ))
        end
    end
    push!(p0, 1/w)
    p0 = Float64.(p0)  # Convert p0 to Vector{Float64}
    ds = 2*len/(n-1)
    cables = []
    for i in 1:n-1
        push!(cables, [i, i+1])
    end
    return cables,p0,len,ds
end
"""
function initializeThread_sin(n, A, w, ϕ)
    p0 = Float64[]
    #calc arc length
    push!(p0, 0.0)  # Start point
    f(s) = sqrt(1 + A^2 * (pi * w)^2 * cos(pi * w * s + ϕ)^2)
    len = (quadgk(f, 0, 1 / w)[1])

    for i in 2:n-1
        s(t) = quadgk(f, 0, t)[1]
        x_inverse = numerical_inverse(s, len * (i - 1) / (n - 1), x_guess=0.1)
        push!(p0, x_inverse)
        push!(p0, 0)
        push!(p0, A * sin(pi * w * x_inverse + ϕ))
    end
    push!(p0, 1 / w)
    p0 = Float64.(p0)  # Convert p0 to Vector{Float64}
    ds = 2 * len / (n - 1)
    cables = []
    for i in 1:n-1
        push!(cables, [i, i + 1])
    end
    return cables, p0, len, ds
end
function initializeUnitCell(number_of_threads, A, wR, wC, n)
    threads = []
    dsR = 0.0
    dsC = 0.0
    for i in 1:1 #rows
        ϕ = (i % 2 == 1) ? 0 : pi
        shift = (i % 2 == 1) ? (2 / wC) / 4 : 3 * (2 / wC) / 4
        cables, p0, len, dsR = initializeThread_sin(n, A, wR, ϕ)
        for j in 2+1:3:length(p0)-1
            p0[j] += shift
        end
        push!(threads, p0)
    end

    for i in 1:1 #coloumns

        ϕ = (i % 2 == 1) ? pi : 0
        shift = (i % 2 == 1) ? (2 / wR) / 4 : 3 * (2 / wR) / 4
        cables, p0, len, dsC = initializeThread_sin(n, A, wC, ϕ)
        q0 = Float64[]
        push!(threads, p0[1]) # Start point
        for i in 1+1:3:length(p0)-1
            push!(q0, p0[i+1] + shift)
            push!(q0, p0[i])
            push!(q0, p0[i+2])
        end
        push!(threads, q0)
        push!(threads, p0[end])
    end
    return threads, dsR, dsC
end

function initialBars(threads, n)
    thread = []
    for i in 1:size(threads)[1]
        push!(thread, threads[i][1:end-1]) # Convert each thread to Vector{Float64}
    end
    cables = []
    push!(cables, [thread[1][3*Int(ceil(n / 4) - 1)-2:3*Int(ceil(n / 4) - 1)], thread[3][3*Int(ceil(n / 4) - 1)-2:3*Int(ceil(n / 4) - 1)]])
    push!(cables, [thread[1][3*Int(ceil(3 * n / 4) - 1)-2:3*Int(ceil(3 * n / 4) - 1)], thread[4][3*Int(ceil(n / 4) - 1)-2:3*Int(ceil(n / 4) - 1)]])
    push!(cables, [thread[2][3*Int(ceil(3 * n / 4) - 1)-2:3*Int(ceil(3 * n / 4) - 1)], thread[4][3*Int(ceil(3 * n / 4) - 1)-2:3*Int(ceil(3 * n / 4) - 1)]])
    push!(cables, [thread[2][3*Int(ceil(n / 4) - 1)-2:3*Int(ceil(n / 4) - 1)], thread[3][3*Int(ceil(3 * n / 4) - 1)-2:3*Int(ceil(3 * n / 4) - 1)]])

    for i in 1:(n-5)/4-1

        push!(cables, [thread[1][3*Int(ceil(n / 4) - 1 - i)-2:3*Int(ceil(n / 4) - 1 - i)], thread[3][3*Int(ceil(n / 4) - 1 - i)-2:3*Int(ceil(n / 4) - 1 - i)]])
        push!(cables, [thread[1][3*Int(ceil(3 * n / 4) - 1 + i)-2:3*Int(ceil(3 * n / 4) - 1 + i)], thread[4][3*Int(ceil(n / 4) - 1 - i)-2:3*Int(ceil(n / 4) - 1 - i)]])
        push!(cables, [thread[2][3*Int(ceil(3 * n / 4) - 1 + i)-2:3*Int(ceil(3 * n / 4) - 1 + i)], thread[4][3*Int(ceil(3 * n / 4) - 1 + i)-2:3*Int(ceil(3 * n / 4) - 1 + i)]])
        push!(cables, [thread[2][3*Int(ceil(n / 4) - 1 - i)-2:3*Int(ceil(n / 4) - 1 - i)], thread[3][3*Int(ceil(3 * n / 4) - 1 + i)-2:3*Int(ceil(3 * n / 4) - 1 + i)]])

        push!(cables, [thread[1][3*Int(ceil(n / 4) - 1 + i)-2:3*Int(ceil(n / 4) - 1 + i)], thread[3][3*Int(ceil(n / 4) - 1 + i)-2:3*Int(ceil(n / 4) - 1 + i)]])
        push!(cables, [thread[1][3*Int(ceil(3 * n / 4) - 1 - i)-2:3*Int(ceil(3 * n / 4) - 1 - i)], thread[4][3*Int(ceil(n / 4) - 1 + i)-2:3*Int(ceil(n / 4) - 1 + i)]])
        push!(cables, [thread[2][3*Int(ceil(3 * n / 4) - 1 - i)-2:3*Int(ceil(3 * n / 4) - 1 - i)], thread[4][3*Int(ceil(3 * n / 4) - 1 - i)-2:3*Int(ceil(3 * n / 4) - 1 - i)]])
        push!(cables, [thread[2][3*Int(ceil(n / 4) - 1 + i)-2:3*Int(ceil(n / 4) - 1 + i)], thread[3][3*Int(ceil(3 * n / 4) - 1 - i)-2:3*Int(ceil(3 * n / 4) - 1 - i)]])
    end

    return cables
    # the minus 1 is because the boundaries are not included yet.
end

function addBoundarytoThreats(threads, wR, wC)
    threadsboundaries = []
    for i in 1:size(threads)[1]
        if i == 1
            shift = (2 / wC) / 4
            vec = vcat([threads[i][1], 0.0 + shift, 0.0], threads[i][2:end-1], [threads[i][end], 0.0 + shift, 0.0])
        end

        if i == 2
            shift = (2 / wR) / 4
            vec = vcat([0.0 + shift, threads[i][1], 0.0], threads[i][2:end-1], [0.0 + shift, threads[i][end], 0.0])
        end

        push!(threadsboundaries, vec)
    end
    return threadsboundaries
end
function plot_unit_cell!(ax, threads, n, wR, wC)
    #threads is a flat array of threads
    threads = [collect(part) for part in Iterators.partition(threads, 3 * (n - 2) + 2)]

    #cables = initialBars(threads, n)
    threads = addBoundarytoThreats(threads, wR, wC)

    for thread in threads
        points = map(i -> (Float32(thread[i]), Float32(thread[i+1]), Float32(thread[i+2])), 1:3:length(thread))
        scatter!(ax, points, markersize=5, color=:blue)
        lines!(ax, points, color=:blue)  # Attach points with lines
    end


    #display(fig)
end


function euler_elastica_energy(threads, n, wR, wC, dsR, dsC, r, l0r, l0c, kb; r_core=0.1, p_squeeze=2.0, k_squeeze=1.0)
    threads = [collect(part) for part in Iterators.partition(threads, 3 * (n - 2) + 2)]
    #cables = initialBars(threads, n)
    threads = addBoundarytoThreats(threads, wR, wC)
    E = 0.0
    Estretch = 0.0
    Ebending = 0.0
    Ebars = 0.0

    for j in 1:length(threads)
        thread = threads[j]
        ds = (j % 2 == 1) ? l0r / (n - 1) : l0c / (n - 1)
        qpoints = reshape(thread, (3, n))
        qpoints = qpoints'
        lens = calclencables(qpoints)
        dss = calclenfidcables(qpoints)
        for i in 1:size(qpoints, 1)-1
            stretch_energy = 10 * 0.5 * n * (lens[i] - ds)^2
            if !isfinite(stretch_energy)
                error("Stretch energy is not finite: $stretch_energy")
            end
            E += stretch_energy
            Estretch += stretch_energy
        end
        angles = calcanglecables(qpoints)
        for i in 1:size(qpoints, 1)-2
            clamped_angle = clamp(angles[i], -1.0, 1.0)
            #bending_energy = kb*0.5 *(r)^2 *(1-clamped_angle) /((lens[i]+lens[i+1])/2)
            bending_energy = kb * 0.5 * (2 * r)^2 * (1 - clamped_angle)
            if !isfinite(bending_energy)
                error("Bending energy is not finite: $bending_energy")
            end
            E += bending_energy
            Ebending += bending_energy

        end

    end

    # Repulsion term (Previous implementation parameters)
    a = 1e-2
    σ = 2 * r
    ε = 100
    c = 0.8

    # New Squeezing / Compression energy term (Inverse power law for soft-shell, hard-core yarn)
    two_r = 2 * r
    two_rcore = 2 * r_core
    denom = two_r - two_rcore
    if denom <= 0
        error("2*r must be strictly greater than 2*r_core")
    end
    prefactor = k_squeeze * (denom^2) / (p_squeeze * (p_squeeze - 1))

    for i in 1:1
        for j in 2:2

            for p1 in 1:3:length(threads[i])
                for p2 in 1:3:length(threads[j])
                    d = norm(threads[i][p1:p1+2] - threads[j][p2:p2+2])
                    if d <= 0
                        error("Distance between threads is zero or negative: $d")
                    end

                    # Previous repulsion potential formula (kept as comment):
                    # repulsion_energy_old = (d <= 1.0) ? c * (1 / d - 1) : 0.0

                    # New squeezing potential formula:
                    zeta = (d - two_rcore) / denom
                    if zeta < 1.0
                        zeta_clamped = max(zeta, 1e-8)
                        repulsion_energy = prefactor * (zeta_clamped^(1 - p_squeeze) - 1.0 - (p_squeeze - 1) * (1.0 - zeta_clamped)) * dsR * dsC
                    else
                        repulsion_energy = 0.0
                    end

                    if !isfinite(repulsion_energy)
                        error("Repulsion energy is not finite: $repulsion_energy")
                    end
                    E += repulsion_energy
                    Ebars += repulsion_energy
                    """
                    if repulsion_energy > 10^2
                        println("Energy exceeded threshold: $repulsion_energy")
                    else
                        if 2*r-d < 0
                        #println("dis=: $d")
                        end
                        
                    end
                    """
                end
            end


        end
    end

    return E, Estretch, Ebending, Ebars
end

function optimize_elastica_energy(p0, n, wR, wC, dsR, dsC, r, l0r, l0c, kb; tol=1e-3, max_iter=1000, r_core=0.1, p_squeeze=2.0, k_squeeze=1.0)
    p0 = Float64.(p0)
    function objective(p)
        return euler_elastica_energy(p, n, wR, wC, dsR, dsC, r, l0r, l0c, kb; r_core=r_core, p_squeeze=p_squeeze, k_squeeze=k_squeeze)[1]
    end
    options = Optim.Options(g_abstol=tol, iterations=max_iter)
    result = optimize(objective, p0, GradientDescent(), Optim.Options(g_tol=1e-5,
        iterations=2000,
        store_trace=false,
        show_trace=false,
        show_warnings=false))
    #result = optimize(objective, p0, BFGS(), options)

    grad = ForwardDiff.gradient(objective, result.minimizer)
    println("Gradient norm at convergence: ", norm(grad))
    p_opt = result.minimizer
    E_min = result.minimum

    return p_opt, E_min
end

r = 0.5
r_core = 0.3
p_squeeze = 3.0
k_squeeze = 1.0
ϵ = 0.0
res = 1e-4

number_of_threads = 2
A = 1.0
n = 16 #n points in each thread. n-5 should be devided by 4 as there are 3 zeros and 2 extermal points
wR = 0.3
wC = 0.3
kb = 1.0
# `folder` should be defined outside the loop, e.g.:
folder = "bending1_250726_squeez_and_core_ks_1_ps_3_rc_0p3"
mkpath(folder)

# Loop over all combinations of wR and wC

for l0r in [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3, 2.5, 2.7, 2.9, 3.1, 3.3, 3.5]
    for l0c in [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3, 2.5, 2.7, 2.9, 3.1, 3.3, 3.5]
        println("Processing l0r = $l0r , l0c = $l0c ")

        checkfile = joinpath(folder, "unit_cell_n_$(n)_l0r_$(l0r)_l0c_$(l0c)_kb_$(kb).png")
        """
        if isfile(checkfile)
            println("Output file already exists, skipping l0r=$l0r l0c=$l0c: $checkfile")
            continue
        end
        checkfile = joinpath(folder, "unit_cell_n_$(n)_l0r_$(l0c)_l0c_$(l0r)_kb_$(kb).png")
        if isfile(checkfile)
            println("Output file already exists, skipping l0r=$l0c l0c=$l0r: $checkfile")
            continue
        end
        """
        #for l0c in [2.0,2.3]
        #println("Processing l0r = $l0r , loc = $l0c ")
        #if abs(l0r - l0c) > 1e-12
        #    println("Skipping l0r = $l0r , l0c = $l0c (no equal)")
        #    continue
        #end
        # Initialize unit cell
        (threads0, dsR, dsC) = initializeUnitCell(number_of_threads, A, wR, wC, n)

        # Flatten threads for optimization
        flat_threads0 = vcat(threads0...)

        # Compute initial energy
        E0, Es0, Ebending0, Ebars0 = euler_elastica_energy(flat_threads0, n, wR, wC, dsR, dsC, r, l0r, l0c, kb; r_core=r_core, p_squeeze=p_squeeze, k_squeeze=k_squeeze)
        println("Initial Energy (E0): $E0")
        println("Initial Stretch Energy: $Es0")

        println("Initial Bending Energy: $Ebending0")
        println("Initial Bars Energy: $Ebars0")

        # Optimize threads
        (threads, E) = optimize_elastica_energy(flat_threads0, n, wR, wC, dsR, dsC, r, l0r, l0c, kb; r_core=r_core, p_squeeze=p_squeeze, k_squeeze=k_squeeze)
        println("Optimized Energy (E): $E")
        _, Estretch, Ebending, Ebars = euler_elastica_energy(threads, n, wR, wC, dsR, dsC, r, l0r, l0c, kb; r_core=r_core, p_squeeze=p_squeeze, k_squeeze=k_squeeze)
        println("Stretch Energy: $Estretch")
        println("Bending Energy: $Ebending")
        println("Bars Energy: $Ebars")
        # Add boundaries to optimized threads
        threads111 = vcat(threads...)
        threads11 = [collect(part) for part in Iterators.partition(threads111, 3 * (n - 2) + 2)]
        threads1 = addBoundarytoThreats(threads11, wR, wC)

        threads000 = vcat(threads0...)
        threads00 = [collect(part) for part in Iterators.partition(threads000, 3 * (n - 2) + 2)]
        threadsi0 = addBoundarytoThreats(threads00, wR, wC)

        threadsf = threads1
        # Save results to a file
        timestamp = Dates.format(now(), "yyyy-mm-dd")
        filename = joinpath(folder, "threads_n_$(n)_l0r_$(l0r)_l0c_$(l0c)_kb_$(kb).txt")
        writedlm(filename, threadsf)


        # Compute lengths
        fr(s) = sqrt(1 + A^2 * (pi * wR)^2 * cos(pi * wR * s)^2)
        fc(s) = sqrt(1 + A^2 * (pi * wC)^2 * cos(pi * wC * s)^2)
        lenir = (quadgk(fr, 0, 1 / wR)[1])
        lenic = (quadgk(fc, 0, 1 / wC)[1])
        println("LiR: $lenir")
        println("LiC: $lenic")
        nn = div(length(threadsf[1]), 3)
        println("nn: $nn")
        lenr = sum(calclencables(reshape(threadsf[1], (3, nn))'))
        lenc = sum(calclencables(reshape(threadsf[2], (3, nn))'))
        println("LR: $lenr")
        println("LC: $lenc")

        ax0 = -threadsi0[1][1] + threadsi0[1][end-2]
        ay0 = -threadsi0[2][2] + threadsi0[2][end-1]
        println("Ax0: $ax0")
        println("Ay0: $ay0")

        ax = -threadsf[1][1] + threadsf[1][end-2]
        ay = -threadsf[2][2] + threadsf[2][end-1]
        println("Ax: $ax")
        println("Ay: $ay")
        # Calculate minimal distance between threads
        println("Calculating minimal and mean distance between threads...")
        points1 = reshape(threadsf[1], (3, nn))'
        points2 = reshape(threadsf[2], (3, nn))'

        distances = Float64[]
        for i in 1:nn
            for j in 1:nn
                dist = norm(points1[i, :] - points2[j, :])
                push!(distances, dist)
            end
        end

        min_dist = minimum(distances)
        mean_dist = sum(distances) / length(distances)

        println("Minimal distance between threads: $min_dist")
        println("Mean distance between threads: $mean_dist")



        df = DataFrame(
            Name=["lr0", "lc0", "lrf", "lcf", "E0", "Ef", "Estretch", "Ebending", "Ebars", "ax0", "ay0", "ax", "ay", "min_dist", "mean_dist"],
            Value=[lenir, lenic, lenr, lenc, E0, E, Estretch, Ebending, Ebars, ax0, ay0, ax, ay, min_dist, mean_dist],
        )
        filenamed = joinpath(folder, "data_n_$(n)_l0r_$(l0r)_l0c_$(l0c)_kb_$(kb).csv")
        CSV.write(filenamed, df)
        println("Results saved to $filename")
        # Plot results
        fig = Figure(scene=(1200, 600))
        ax1 = Axis3(fig[1, 1], title="Initial Threads", aspect=(1, 1, 1))
        ax2 = Axis3(fig[1, 2], title="Optimized Threads", aspect=(1, 1, 1))

        plot_unit_cell!(ax1, vcat(threads0...), n, wR, wC)
        plot_unit_cell!(ax2, vcat(threads...), n, wR, wC)

        #display(fig)
        save(joinpath(folder, "unit_cell_n_$(n)_l0r_$(l0r)_l0c_$(l0c)_kb_$(kb).png"), fig)
    end

end