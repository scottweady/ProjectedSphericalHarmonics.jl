using Test
using LinearAlgebra
using FFTW
using ProjectedSphericalHarmonics

# Verify that TriangularOperator mul! matches the functional triangular-array
# operators at two discretization sizes (one odd MR, one even MR).

for MR in (10, 11)
    D     = disk(MR, MR)
    X     = real.(D.ζ)
    Y     = imag.(D.ζ)
    lmax  = D.Mr
    Mspan = vec(Array(D.Mspan))

    f  = exp.(-X .* Y) .* cos.(X .^ 2) .+ im .* exp.(-X .* Y) .* sin.(Y .^ 2)
    f̂  = psh_triangular(f, D)

    # _lmax fix: f̂.lmax must equal D.Mr for both even and odd MR
    @test f̂.lmax == lmax

    # ── Ĝ ─────────────────────────────────────────────────────────────────────
    @testset "Ĝ_operator vs Ĝ (MR=$MR)" begin
        op  = Ĝ_operator(lmax, Mspan)
        ref = Ĝ(f̂)
        res = op * f̂
        @test norm(res - ref) < 1e-12
    end

    # ── ζ_∂Ĝ∂ζ ───────────────────────────────────────────────────────────────
    @testset "ζ_∂Ĝ∂ζ_operator vs ζ_∂Ĝ∂ζ (MR=$MR)" begin
        op  = ζ_∂Ĝ∂ζ_operator(lmax, Mspan)
        ref = ζ_∂Ĝ∂ζ(f̂)
        res = op * f̂
        @test norm(res - ref) < 1e-12
    end

    # ── ζ̄_∂Ĝ∂ζ̄ ──────────────────────────────────────────────────────────────
    @testset "ζ̄_∂Ĝ∂ζ̄_operator vs ζ̄_∂Ĝ∂ζ̄ (MR=$MR)" begin
        op  = ζ̄_∂Ĝ∂ζ̄_operator(lmax, Mspan)
        ref = ζ̄_∂Ĝ∂ζ̄(f̂)
        res = op * f̂
        @test norm(res - ref) < 1e-12
    end

    # ── ∂²Ĝ∂ζ∂ζ̄ ─────────────────────────────────────────────────────────────
    @testset "∂²Ĝ∂ζ∂ζ̄_operator vs ∂²Ĝ∂ζ∂ζ̄ (MR=$MR)" begin
        op  = ∂²Ĝ∂ζ∂ζ̄_operator(lmax, Mspan)
        ref = ∂²Ĝ∂ζ∂ζ̄(f̂)
        res = op * f̂
        @test norm(res - ref) < 1e-12
    end

    # ── r_∂Ĝ∂r ───────────────────────────────────────────────────────────────
    @testset "r_∂Ĝ∂r_operator vs r_∂Ĝ∂r (MR=$MR)" begin
        op  = r_∂Ĝ∂r_operator(lmax, Mspan)
        ref = r_∂Ĝ∂r(f̂)
        res = op * f̂
        @test norm(res - ref) < 1e-12
    end

    # ── ∂Ĝ∂ζ (shift −1) ──────────────────────────────────────────────────────
    @testset "∂Ĝ∂ζ_operator vs ∂Ĝ∂ζ (MR=$MR)" begin
        op  = ∂Ĝ∂ζ_operator(lmax, Mspan)
        ref = ∂Ĝ∂ζ(f̂)
        res = op * f̂
        for m in Mspan
            m_out = m - 1
            size_current_m(lmax, m_out) > 0 || continue
            @test norm(mode_coefficients(res, m_out) - mode_coefficients(ref, m_out)) < 1e-12
        end
    end

    # ── ∂Ĝ∂ζ̄ (shift +1) ──────────────────────────────────────────────────────
    @testset "∂Ĝ∂ζ̄_operator vs ∂Ĝ∂ζ̄ (MR=$MR)" begin
        op  = ∂Ĝ∂ζ̄_operator(lmax, Mspan)
        ref = ∂Ĝ∂ζ̄(f̂)
        res = op * f̂
        for m in Mspan
            m_out = m + 1
            size_current_m(lmax, m_out) > 0 || continue
            @test norm(mode_coefficients(res, m_out) - mode_coefficients(ref, m_out)) < 1e-12
        end
    end

    # ── ∂²Ĝ∂ζ² (shift −2) ────────────────────────────────────────────────────
    @testset "∂²Ĝ∂ζ²_operator vs ∂²Ĝ∂ζ² (MR=$MR)" begin
        op  = ∂²Ĝ∂ζ²_operator(lmax, Mspan)
        ref = ∂²Ĝ∂ζ²(f̂)
        res = op * f̂
        for m in Mspan
            m_out = m - 2
            size_current_m(lmax, m_out) > 0 || continue
            @test norm(mode_coefficients(res, m_out) - mode_coefficients(ref, m_out)) < 1e-12
        end
    end

    # ── ∂²Ĝ∂ζ̄² (shift +2) ────────────────────────────────────────────────────
    @testset "∂²Ĝ∂ζ̄²_operator vs ∂²Ĝ∂ζ̄² (MR=$MR)" begin
        op  = ∂²Ĝ∂ζ̄²_operator(lmax, Mspan)
        ref = ∂²Ĝ∂ζ̄²(f̂)
        res = op * f̂
        for m in Mspan
            m_out = m + 2
            size_current_m(lmax, m_out) > 0 || continue
            @test norm(mode_coefficients(res, m_out) - mode_coefficients(ref, m_out)) < 1e-12
        end
    end

    # ── aliasing=true: extra output row matches Ĝᵐ! with aliased res ──────────
    @testset "Ĝ_operator aliasing=true per-frequency (MR=$MR)" begin
        op = Ĝ_operator(lmax, Mspan; aliasing=true)
        for (i, m) in enumerate(Mspan)
            nc  = size(op.matrices[i], 2)
            nc == 0 && continue
            nr  = size(op.matrices[i], 1)
            f_m     = mode_coefficients(f̂, m)
            res_ref = zeros(ComplexF64, nr)
            Ĝᵐ!(res_ref, f_m, lmax, m)
            @test norm(op.matrices[i] * f_m - res_ref) < 1e-12
        end
    end
end
