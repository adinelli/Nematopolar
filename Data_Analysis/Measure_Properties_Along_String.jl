# Compute the density gradients using finite differences.
function Compute_∇ρ!(ρ, ∇ρ, N, Δ)
    for i in 1:N
        for j in 1:N
            # Indices of nieghbouring boxes, i+, i-, j+, j-
            iplus = mod(i+1,1:N) 
            imin  = mod(i-1,1:N) 
            jplus = mod(j+1,1:N) 
            jmin  = mod(j-1,1:N)

            # Finite differences
            ∇ρ[i,j,1] = 0.5*(ρ[iplus,j]-ρ[imin,j])/Δ  # ∂xρ
            ∇ρ[i,j,2] = 0.5*(ρ[i,jplus]-ρ[i,jmin])/Δ  # ∂yρ
        end
    end
    return nothing
end

# Compute nematic-tensor gradients using finite differences.
function Compute_∇Q!(Q, ∇Q, ΔQ, N, Δ)
    Δ2 = Δ*Δ
    for i in 1:N
        for j in 1:N
            # Indices of nieghbouring boxes, i+, i-, j+, j-
            iplus = mod(i+1,1:N) 
            imin  = mod(i-1,1:N) 
            jplus = mod(j+1,1:N) 
            jmin  = mod(j-1,1:N)

            Qx_ij = Q[i,j,1];
            Qy_ij = Q[i,j,2];

            # Finite differences
            ∇Q[i,j,1] = 0.5*(Q[iplus,j,1]-Q[imin,j,1])/Δ  # ∂xQ1
            ∇Q[i,j,2] = 0.5*(Q[iplus,j,2]-Q[imin,j,2])/Δ  # ∂xQ2
            ∇Q[i,j,3] = 0.5*(Q[i,jplus,1]-Q[i,jmin,1])/Δ  # ∂yQ1
            ∇Q[i,j,4] = 0.5*(Q[i,jplus,2]-Q[i,jmin,2])/Δ  # ∂yQ2

            # Laplacians
            ΔQ[i,j,1] = (Q[iplus,j,1]+Q[imin,j,1]+Q[i,jplus,1]+Q[i,jmin,1]-4*Qx_ij)/Δ2
            ΔQ[i,j,2] = (Q[iplus,j,2]+Q[imin,j,2]+Q[i,jplus,2]+Q[i,jmin,2]-4*Qy_ij)/Δ2 
        end
    end
    return nothing
end

# Compute polarity gradients using finite differences.
function Compute_∇P!(P, ∇P, ΔP, N, Δ)
    Δ2 = Δ*Δ

    for i in 1:N
        for j in 1:N
            # Indices of nieghbouring boxes, i+, i-, j+, j-
            iplus = mod(i+1,1:N) 
            imin  = mod(i-1,1:N) 
            jplus = mod(j+1,1:N) 
            jmin  = mod(j-1,1:N)

            Px_ij = P[i,j,1];
            Py_ij = P[i,j,2];

            # Finite differences
            ∇P[i,j,1] = 0.5*(P[iplus,j,1]-P[imin,j,1])/Δ  # ∂xP1
            ∇P[i,j,2] = 0.5*(P[iplus,j,2]-P[imin,j,2])/Δ  # ∂xP2
            ∇P[i,j,3] = 0.5*(P[i,jplus,1]-P[i,jmin,1])/Δ  # ∂yP1
            ∇P[i,j,4] = 0.5*(P[i,jplus,2]-P[i,jmin,2])/Δ  # ∂yP2

            # Laplacians
            ΔP[i,j,1] = (P[iplus,j,1]+P[imin,j,1]+P[i,jplus,1]+P[i,jmin,1]-4*Px_ij)/Δ2
            ΔP[i,j,2] = (P[iplus,j,2]+P[imin,j,2]+P[i,jplus,2]+P[i,jmin,2]-4*Py_ij)/Δ2 
        end
    end
    return nothing
end

# Compute the non-viscous stress tensor and the molecular field for the polar and nematic fields.
function Compute_Ericksen_Stress!(σs, σa, Π, ρ_, ∇ρ, P, ∇P, ΔP, Q, ∇Q, ΔQ, H, N, a, αp, βp, kp, αQ, βQ, kQ, χ, ρ0)
    for i in 1:N
        for j in 1:N
            # Define fields
            ρ      = ρ_[i,j];
            ρ0_rec = 1.0/ρ0;
            Px   = P[i,j,1];   Py   = P[i,j,2];
            Q1   = Q[i,j,1];   Q2   = Q[i,j,2];
            # Density gradients
            ∂xρ  = ∇ρ[i,j,1];  ∂yρ  = ∇ρ[i,j,2];
            # Polarity gradients
            ∂xPx = ∇P[i,j,1];  ∂xPy = ∇P[i,j,2]; 
            ∂yPx = ∇P[i,j,3];  ∂yPy = ∇P[i,j,4]; 
            # Nematic field gradients
            ∂xQ1 = ∇Q[i,j,1];  ∂xQ2 = ∇Q[i,j,2]; 
            ∂yQ1 = ∇Q[i,j,3];  ∂yQ2 = ∇Q[i,j,4]; 
            # Laplacians
            ΔPx  = ΔP[i,j,1]; ΔPy  = ΔP[i,j,2];
            ΔQ1  = ΔQ[i,j,1]; ΔQ2  = ΔQ[i,j,2];

            # Squared modulus of the polarization field and its gradient
            P2  = Px*Px + Py*Py
            P4  = P2*P2
            ∇P2 = ∂xPx^2+∂xPy^2+∂yPx^2+∂yPy^2
            QQ  = 2*(Q1*Q1 + Q2*Q2)                # Trace of Q^2
            Q4  = QQ*QQ                            # Trace of Q^4
            ∇QQ = 2*(∂xQ1^2+∂xQ2^2+∂yQ1^2+∂yQ2^2)

            # Compute chemical potential and molecular field
            μ_ij = a*ρ^3 + ρ*(-1.5*ρ*ρ0_rec*αp*P2 + 0.5*βp*P4 + kp*∇P2
                            -1.5*ρ*ρ0_rec*αQ*QQ +     βQ*Q4 + kQ*∇QQ
                            +χ*(Q1*(Py*Py-Px*Px)-2*Q2*Px*Py) );

            # Molecular field for polar field
            hx = -ρ^2*(βp*P2-αp*ρ*ρ0_rec)*Px + kp*ΔPx*ρ^2 + 2*kp*ρ*(∂xρ*∂xPx+∂yρ*∂yPx) + ρ^2*χ*(Q2*Py+Q1*Px);
            hy = -ρ^2*(βp*P2-αp*ρ*ρ0_rec)*Py + kp*ΔPy*ρ^2 + 2*kp*ρ*(∂xρ*∂xPy+∂yρ*∂yPy) + ρ^2*χ*(Q2*Px-Q1*Py);
            # Molecular filed for nematic field
            H1 = -2*ρ^2*(2*βQ*QQ-αQ*ρ*ρ0_rec)*Q1 + 2*kQ*ΔQ1*ρ^2 + 4*kQ*ρ*(∂xρ*∂xQ1+∂yρ*∂yQ1) + ρ^2*χ*0.5*(Px^2-Py^2); H[i,j,1] = H1;
            H2 = -2*ρ^2*(2*βQ*QQ-αQ*ρ*ρ0_rec)*Q2 + 2*kQ*ΔQ2*ρ^2 + 4*kQ*ρ*(∂xρ*∂xQ2+∂yρ*∂yQ2) + ρ^2*χ*Px*Py;           H[i,j,2] = H2;

            # f - ρμ = -(Hydrostatic pressure)
            f_ρμ = 0.25*a*ρ^4 + ρ^2*(-0.5*αp*ρ*ρ0_rec*P2 + 0.25*βp*P4 + 0.5*kp*∇P2 
                                    -0.5*αQ*ρ*ρ0_rec*QQ +  0.5*βQ*Q4 + 0.5*kQ*∇QQ 
                                    +0.5*χ*(Q1*(Py*Py-Px*Px)-2*Q2*Px*Py)) -ρ*μ_ij;
            Π[i,j] = -f_ρμ;

            # Ericksen stress tensor
            σs[i,j,1] = f_ρμ + (- ρ^2*kp*(∂xPx^2+∂xPy^2) - ρ^2*kQ*2*(∂xQ1^2+∂xQ2^2));
            σs[i,j,4] = f_ρμ + (- ρ^2*kp*(∂yPx^2+∂yPy^2) - ρ^2*kQ*2*(∂yQ1^2+∂yQ2^2));
            σs[i,j,2] = - ρ^2*(kp*(∂xPx*∂yPx+∂xPy*∂yPy) + 2*kQ*(∂xQ1*∂yQ1+∂xQ2*∂yQ2));;
            σs[i,j,3] = - ρ^2*(kp*(∂xPx*∂yPx+∂xPy*∂yPy) + 2*kQ*(∂xQ1*∂yQ1+∂xQ2*∂yQ2));;

            # Antisymmetric part of the Ericksen stress tensor
            σa[i,j] = 0.5*(Px*hy-hx*Py) + 2*(Q1*H2-H1*Q2);
        end
    end
    return nothing
end


# Compute force stemming from the anti-symmetric stress.
function Compute_Antisymmetric_Force!(σa, F, N, Δ)
    Δ2 = Δ*Δ

    for i in 1:N
        for j in 1:N
            # Indices of nieghbouring boxes, i+, i-, j+, j-
            iplus = mod(i+1,1:N) 
            imin  = mod(i-1,1:N) 
            jplus = mod(j+1,1:N) 
            jmin  = mod(j-1,1:N)
            
            # Finite differences
            F[i,j,1] =  0.5*(σa[i,jplus]-σa[i,jmin])/Δ  # fx = ∂y σa
            F[i,j,2] = -0.5*(σa[iplus,j]-σa[imin,j])/Δ  # fy = -∂x σa
        end
    end
end


# Compute force as the divergence of the stress tensor.
function Compute_Force!(σ, F, N, Δx, Δy)
       for i in 1:N
        for j in 1:N
            # Indices of nieghbouring boxes, i+, i-, j+, j-
            iplus = mod(i+1,1:N) 
            imin  = mod(i-1,1:N) 
            jplus = mod(j+1,1:N) 
            jmin  = mod(j-1,1:N)
            
            # Forces are computed as the divergence of the stress tensor
            F[i,j,1] =  0.5*( σ[iplus,j,1] - σ[imin,j,1] )/Δx + 0.5*( σ[i,jplus,2] - σ[i,jmin,2] )/Δy 
            F[i,j,2] =  0.5*( σ[iplus,j,3] - σ[imin,j,3] )/Δx + 0.5*( σ[i,jplus,4] - σ[i,jmin,4] )/Δy 
        end
    end
end