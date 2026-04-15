"""
Homework 4 — P1: Move-to-Point Controller
==========================================
A differential-drive robot moves from its current pose to a TARGET POINT (x*, y*).
Orientation at the goal is NOT controlled — only position matters.

FUNCTION SPECIFICATION
-----------------------
State:   [x, y, θ]   — robot pose (position + heading)
Goal:    [x*, y*]    — target point in 2-D

Control law (polar coordinates centred on goal):
  ρ   = sqrt((x*-x)² + (y*-y)²)   distance to goal
  α   = atan2(y*-y, x*-x) - θ     heading error  (bearing to goal)
  α   = wrap to (-π, π]

  v   = k_rho * ρ          (linear  velocity)
  ω   = k_alpha * α        (angular velocity)

  v is clamped to [0, v_max] so the robot always moves forward.
  The controller stops when ρ < ρ_tol.

Kinematics (Euler integration, dt):
  x    += v * cos(θ) * dt
  y    += v * sin(θ) * dt
  θ    += ω * dt

Requirements: pip install numpy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation

# ─────────────────────────────────────────────
# Controller parameters
# ─────────────────────────────────────────────
K_RHO   = 1.0    # gain on distance
K_ALPHA = 3.0    # gain on heading error
V_MAX   = 1.0    # max linear speed  (m/s)
RHO_TOL = 0.05   # goal-reached threshold (m)
DT      = 0.05   # simulation time step (s)
T_MAX   = 30.0   # max simulation time (s)


def wrap_angle(a):
    """Wrap angle to (-π, π]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def move_to_point(start, goal, k_rho=K_RHO, k_alpha=K_ALPHA,
                  v_max=V_MAX, rho_tol=RHO_TOL, dt=DT, t_max=T_MAX):
    """
    Simulate the Move-to-Point controller.

    Parameters
    ----------
    start : (x0, y0, θ0)
    goal  : (x*, y*)

    Returns
    -------
    history : np.ndarray, shape (N, 3)  — [x, y, θ] at each step
    """
    x, y, th = float(start[0]), float(start[1]), float(start[2])
    gx, gy   = float(goal[0]),  float(goal[1])
    history  = [[x, y, th]]

    for _ in np.arange(0, t_max, dt):
        rho   = np.hypot(gx - x, gy - y)
        if rho < rho_tol:
            break
        alpha = wrap_angle(np.arctan2(gy - y, gx - x) - th)
        v     = np.clip(k_rho * rho, 0, v_max)
        omega = k_alpha * alpha
        x  += v * np.cos(th) * dt
        y  += v * np.sin(th) * dt
        th += omega * dt
        th  = wrap_angle(th)
        history.append([x, y, th])

    return np.array(history)


# ─────────────────────────────────────────────
# Demo: multiple goals
# ─────────────────────────────────────────────
cases = [
    ((0, 0, 0),     (4, 3),   "Start (0,0,0°) → Goal (4,3)"),
    ((0, 0, np.pi), (4, 3),   "Start facing away → Goal (4,3)"),
    ((2, 2, 0),     (-1, -1), "Start (2,2) → Goal (-1,-1)"),
    ((0, 0, np.pi/2),(5, 0),  "Start facing up → Goal (5,0)"),
]

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("P1 — Move-to-Point Controller\nRed star = goal, blue arrow = robot heading",
             fontsize=13, fontweight='bold')

for ax, (start, goal, title) in zip(axes.flatten(), cases):
    hist = move_to_point(start, goal)
    t    = np.arange(len(hist)) * DT

    ax.plot(hist[:, 0], hist[:, 1], 'b-', linewidth=2, label='Path')
    ax.plot(start[0], start[1], 'go', markersize=10, label='Start')
    ax.plot(goal[0],  goal[1],  'r*', markersize=14, label='Goal')

    # Draw robot heading arrow at several steps
    for idx in np.linspace(0, len(hist)-1, 8, dtype=int):
        xr, yr, thr = hist[idx]
        ax.annotate('', xy=(xr + 0.25*np.cos(thr), yr + 0.25*np.sin(thr)),
                    xytext=(xr, yr),
                    arrowprops=dict(arrowstyle='->', color='navy', lw=1.5))

    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(fontsize=8); ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.02, f"Steps: {len(hist)}  Time: {len(hist)*DT:.1f}s",
            transform=ax.transAxes, fontsize=8, color='gray')

plt.tight_layout()
plt.savefig("p1_move_to_point.png", dpi=150)
plt.show()

# ─────────────────────────────────────────────
# Animated demo (single case)
# ─────────────────────────────────────────────
hist  = move_to_point((0, 0, np.pi/4), (5, 4))
goal  = (5, 4)

fig2, ax2 = plt.subplots(figsize=(7, 6))
ax2.set_xlim(-1, 7); ax2.set_ylim(-1, 6)
ax2.set_aspect('equal'); ax2.grid(True, alpha=0.3)
ax2.set_title("P1 — Move-to-Point Animation", fontsize=12, fontweight='bold')
ax2.plot(*goal, 'r*', markersize=16, label='Goal')
ax2.plot(hist[0, 0], hist[0, 1], 'go', markersize=10, label='Start')
ax2.legend()

path_line, = ax2.plot([], [], 'b-', linewidth=2)
robot_dot, = ax2.plot([], [], 'bo', markersize=10)
arrow      = ax2.annotate('', xy=(0, 0), xytext=(0, 0),
                           arrowprops=dict(arrowstyle='->', color='red', lw=2))
time_text  = ax2.text(0.02, 0.95, '', transform=ax2.transAxes, fontsize=10)

def animate(i):
    path_line.set_data(hist[:i+1, 0], hist[:i+1, 1])
    robot_dot.set_data([hist[i, 0]], [hist[i, 1]])
    rho = np.hypot(goal[0]-hist[i,0], goal[1]-hist[i,1])
    time_text.set_text(f"t={i*DT:.1f}s   ρ={rho:.2f}m")
    return path_line, robot_dot, time_text

anim = FuncAnimation(fig2, animate, frames=len(hist), interval=30, blit=True)
anim.save("p1_move_to_point_anim.gif", writer='pillow', fps=25)
plt.show()

print("P1 complete. Figures saved: p1_move_to_point.png, p1_move_to_point_anim.gif")

print("""
=== P1 FUNCTION SPECIFICATION ===

move_to_point(start, goal, k_rho, k_alpha, v_max, rho_tol, dt, t_max)

INPUT:
  start    — (x0, y0, θ0)  initial robot pose
  goal     — (x*, y*)      target position

CONTROL LAW:
  ρ     = distance to goal
  α     = bearing to goal minus current heading  (wrapped to ±π)
  v     = clip(k_rho  * ρ,  0, v_max)   → forward speed
  ω     = k_alpha * α                   → turning rate

OUTPUT:  pose history [x, y, θ] at each time step

CONVERGENCE:
  • ρ → 0 iff k_rho > 0 and k_alpha > 0 (Lyapunov: V = ρ²)
  • Stops when ρ < ρ_tol
""")
