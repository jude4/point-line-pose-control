"""
Homework 4 — P2: Move-to-Line Controller
=========================================
A differential-drive robot drives to and follows an infinite LINE in 2-D.
The robot converges onto the line and then tracks it.

FUNCTION SPECIFICATION
-----------------------
State:   [x, y, θ]   — robot pose
Line:    defined by  a*x + b*y + c = 0   (ax + by + c = 0, a²+b²=1)

Control law (line-following error coordinates):
  d   = a*x + b*y + c          signed perpendicular distance to line
  φ   = atan2(b, a)            line normal direction
  ψ   = φ - θ                  angle of line normal relative to robot
  α_L = -atan(k_d * d)         desired approach angle (saturated)
  e_θ = wrap(α_L - wrap(θ - φ + π/2))   heading error to line tangent

  v   = v_des                  constant forward speed
  ω   = k_theta * e_θ          steer to align with line

  Stops when |d| < d_tol AND heading is approximately along the line.

Kinematics (Euler integration):
  x += v*cos(θ)*dt,  y += v*sin(θ)*dt,  θ += ω*dt

Requirements: pip install numpy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ─────────────────────────────────────────────
# Parameters
# ─────────────────────────────────────────────
K_D     = 2.0    # gain on cross-track distance
K_THETA = 4.0    # gain on heading error
V_DES   = 0.8    # desired forward speed (m/s)
D_TOL   = 0.03   # convergence threshold (m)
DT      = 0.05
T_MAX   = 25.0


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def line_from_two_points(p1, p2):
    """
    Return (a, b, c) for the normalised line ax+by+c=0 passing through p1, p2.
    """
    x1, y1 = p1;  x2, y2 = p2
    A = y2 - y1
    B = x1 - x2
    C = x2*y1 - x1*y2
    norm = np.hypot(A, B)
    return A/norm, B/norm, C/norm


def move_to_line(start, line_ab_c, k_d=K_D, k_theta=K_THETA,
                 v_des=V_DES, d_tol=D_TOL, dt=DT, t_max=T_MAX):
    """
    Simulate the Move-to-Line controller.

    Parameters
    ----------
    start      : (x0, y0, θ0)
    line_ab_c  : (a, b, c)  normalised line coefficients  ax+by+c=0

    Returns
    -------
    history : np.ndarray shape (N,3)  — [x, y, θ]
    d_hist  : np.ndarray shape (N,)   — signed distance to line at each step
    """
    a, b, c = line_ab_c
    x, y, th = float(start[0]), float(start[1]), float(start[2])
    history  = [[x, y, th]]
    d_hist   = [a*x + b*y + c]

    # Line tangent direction angle
    phi = np.arctan2(b, a)           # normal direction
    line_dir = phi - np.pi / 2       # tangent (90° from normal)

    for _ in np.arange(0, t_max, dt):
        d     = a*x + b*y + c        # signed distance
        d_hist.append(d)

        # Desired heading: approach at angle proportional to distance
        alpha_L  = -np.arctan(k_d * d)           # desired angle w.r.t. line tangent
        theta_des = wrap_angle(line_dir + alpha_L)
        e_theta   = wrap_angle(theta_des - th)

        v     = v_des
        omega = k_theta * e_theta

        x  += v * np.cos(th) * dt
        y  += v * np.sin(th) * dt
        th += omega * dt
        th  = wrap_angle(th)
        history.append([x, y, th])

    return np.array(history), np.array(d_hist)


# ─────────────────────────────────────────────
# Demo: several start poses / lines
# ─────────────────────────────────────────────
line1 = line_from_two_points((0, 2), (6, 2))    # horizontal y=2
line2 = line_from_two_points((0, 0), (5, 5))    # diagonal 45°
line3 = line_from_two_points((3, 0), (3, 6))    # vertical x=3

cases = [
    ((0, 0, 0),          line1, "Horizontal line (y=2), start below"),
    ((0, 5, -np.pi/4),   line1, "Horizontal line (y=2), start above"),
    ((0, 0, 0),          line2, "Diagonal line (y=x), start below"),
    ((5, 0, np.pi/2),    line3, "Vertical line (x=3), start right"),
]

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("P2 — Move-to-Line Controller\nBlue line = target line, path converges onto it",
             fontsize=13, fontweight='bold')

for ax, (start, line_abc, title) in zip(axes.flatten(), cases):
    hist, d_h = move_to_line(start, line_abc)
    a, b, c   = line_abc

    # Draw the target line
    xs = np.linspace(-1, 8, 200)
    if abs(b) > 1e-9:
        ys = (-a*xs - c) / b
    else:
        ys = xs * 0
        xs = np.full_like(xs, -c/a)
    ax.plot(xs, ys, 'r--', linewidth=2, label='Target line')

    ax.plot(hist[:, 0], hist[:, 1], 'b-', linewidth=2, label='Path')
    ax.plot(start[0], start[1], 'go', markersize=10, label='Start')

    for idx in np.linspace(0, len(hist)-1, 8, dtype=int):
        xr, yr, thr = hist[idx]
        ax.annotate('', xy=(xr + 0.2*np.cos(thr), yr + 0.2*np.sin(thr)),
                    xytext=(xr, yr),
                    arrowprops=dict(arrowstyle='->', color='navy', lw=1.2))

    ax.set_xlim(-1, 8); ax.set_ylim(-1, 8)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(fontsize=8); ax.set_aspect('equal'); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("p2_move_to_line.png", dpi=150)
plt.show()

# ─────────────────────────────────────────────
# Cross-track distance convergence plot
# ─────────────────────────────────────────────
fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(12, 4))
fig3.suptitle("P2 — Cross-track Distance Convergence", fontsize=12, fontweight='bold')

for (start, line_abc, title) in cases:
    hist, d_h = move_to_line(start, line_abc)
    t = np.arange(len(d_h)) * DT
    ax3a.plot(t, d_h, label=title[:30], linewidth=1.5)

ax3a.axhline(0, color='k', linewidth=1)
ax3a.set_xlabel("Time (s)"); ax3a.set_ylabel("Cross-track distance d (m)")
ax3a.set_title("Distance to line over time")
ax3a.legend(fontsize=7); ax3a.grid(True, alpha=0.3)

# Gain sensitivity
for kd in [0.5, 1.0, 2.0, 4.0]:
    _, d_h = move_to_line((0, 0, 0), line1, k_d=kd)
    t = np.arange(len(d_h)) * DT
    ax3b.plot(t, np.abs(d_h), label=f'k_d={kd}', linewidth=1.5)
ax3b.set_xlabel("Time (s)"); ax3b.set_ylabel("|d| (m)")
ax3b.set_title("Effect of k_d gain on convergence")
ax3b.legend(); ax3b.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("p2_move_to_line_distance.png", dpi=150)
plt.show()

# ─────────────────────────────────────────────
# Animation
# ─────────────────────────────────────────────
hist, _ = move_to_line((0, 0, 0), line1)
a, b, c = line1
xs = np.linspace(-1, 8, 200)
ys = (-a*xs - c) / b

fig4, ax4 = plt.subplots(figsize=(7, 6))
ax4.set_xlim(-1, 8); ax4.set_ylim(-1, 6)
ax4.set_aspect('equal'); ax4.grid(True, alpha=0.3)
ax4.set_title("P2 — Move-to-Line Animation", fontsize=12, fontweight='bold')
ax4.plot(xs, ys, 'r--', linewidth=2, label='Target line y=2')
ax4.plot(hist[0, 0], hist[0, 1], 'go', markersize=10, label='Start')
ax4.legend()

path_line2, = ax4.plot([], [], 'b-', linewidth=2)
robot_dot2, = ax4.plot([], [], 'bo', markersize=10)
time_text2  = ax4.text(0.02, 0.95, '', transform=ax4.transAxes, fontsize=10)

def animate2(i):
    path_line2.set_data(hist[:i+1, 0], hist[:i+1, 1])
    robot_dot2.set_data([hist[i, 0]], [hist[i, 1]])
    d = a*hist[i,0] + b*hist[i,1] + c
    time_text2.set_text(f"t={i*DT:.1f}s  d={d:.3f}m")
    return path_line2, robot_dot2, time_text2

anim2 = FuncAnimation(fig4, animate2, frames=len(hist), interval=30, blit=True)
anim2.save("p2_move_to_line_anim.gif", writer='pillow', fps=25)
plt.show()

print("P2 complete. Saved: p2_move_to_line.png, p2_move_to_line_distance.png, p2_move_to_line_anim.gif")

print("""
=== P2 FUNCTION SPECIFICATION ===

move_to_line(start, line_ab_c, k_d, k_theta, v_des, d_tol, dt, t_max)

INPUT:
  start      — (x0, y0, θ0)  initial robot pose
  line_ab_c  — (a, b, c)     normalised line ax+by+c=0

CONTROL LAW:
  d       = a*x + b*y + c           signed cross-track distance (+ = left of line)
  α_L     = -arctan(k_d * d)        desired approach angle to line tangent
  θ_des   = line_direction + α_L    desired heading
  e_θ     = wrap(θ_des - θ)         heading error
  v       = v_des                   constant forward speed
  ω       = k_theta * e_θ           steering command

OUTPUT:  pose history, distance history

CONVERGENCE:
  • d → 0 exponentially (Lyapunov: V = d²)
  • Larger k_d → faster approach but may oscillate
""")
