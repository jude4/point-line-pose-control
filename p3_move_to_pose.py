"""
Homework 4 — P3: Move-to-Pose Controller
=========================================
A differential-drive robot drives to a TARGET POSE (x*, y*, θ*).
Both position AND orientation must converge.

FUNCTION SPECIFICATION
-----------------------
State:   [x, y, θ]       — current pose
Goal:    [x*, y*, θ*]    — target pose (position + orientation)

Control law (polar error coordinates):
  Δx  = x* - x,   Δy = y* - y
  ρ   = sqrt(Δx² + Δy²)              distance to goal
  λ   = atan2(Δy, Δx)                angle of goal from current position
  α   = wrap(λ - θ)                  bearing error  (angle to face goal)
  β   = wrap(θ* - λ)                 final heading correction  (goal orientation correction)

  v   = k_rho   * ρ                  forward speed
  ω   = k_alpha * α  +  k_beta * β   steering: combine bearing + final heading

Stability condition (Lyapunov):
  k_rho > 0,  k_beta < 0,  k_alpha - k_rho > 0

Kinematics:
  x += v*cos(θ)*dt,  y += v*sin(θ)*dt,  θ += ω*dt

When ρ < ρ_tol the robot fine-tunes orientation:
  ω = k_final * wrap(θ* - θ)    (pure rotation, v=0)
Stops when ρ < ρ_tol AND |θ* - θ| < θ_tol.

Requirements: pip install numpy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyArrow

# ─────────────────────────────────────────────
# Parameters
# ─────────────────────────────────────────────
K_RHO   =  1.0    # gain on distance
K_ALPHA =  3.0    # gain on bearing error
K_BETA  = -1.5    # gain on final heading  (MUST be negative for stability)
K_FINAL =  2.0    # pure-rotation gain after reaching position
V_MAX   =  1.0
RHO_TOL =  0.05   # position threshold (m)
TH_TOL  =  0.02   # heading threshold (rad)
DT      =  0.05
T_MAX   =  40.0


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def move_to_pose(start, goal,
                 k_rho=K_RHO, k_alpha=K_ALPHA, k_beta=K_BETA,
                 k_final=K_FINAL, v_max=V_MAX,
                 rho_tol=RHO_TOL, th_tol=TH_TOL, dt=DT, t_max=T_MAX):
    """
    Simulate the Move-to-Pose controller.

    Parameters
    ----------
    start : (x0, y0, θ0)
    goal  : (x*, y*, θ*)

    Returns
    -------
    history  : np.ndarray (N, 3)   — [x, y, θ] at each step
    rho_hist : np.ndarray (N,)     — distance to goal
    err_hist : np.ndarray (N,)     — heading error |θ* - θ|
    """
    x, y, th = float(start[0]), float(start[1]), float(start[2])
    gx, gy, gth = float(goal[0]), float(goal[1]), float(goal[2])

    history  = [[x, y, th]]
    rho_hist = []
    err_hist = []

    for _ in np.arange(0, t_max, dt):
        dx, dy = gx - x, gy - y
        rho    = np.hypot(dx, dy)
        th_err = abs(wrap_angle(gth - th))

        rho_hist.append(rho)
        err_hist.append(th_err)

        if rho < rho_tol and th_err < th_tol:
            break

        if rho < rho_tol:
            # Phase 2: in-place rotation to final heading
            v     = 0.0
            omega = k_final * wrap_angle(gth - th)
        else:
            # Phase 1: drive toward goal with heading control
            lam   = np.arctan2(dy, dx)
            alpha = wrap_angle(lam - th)
            beta  = wrap_angle(gth - lam)

            v     = np.clip(k_rho * rho, 0, v_max)
            omega = k_alpha * alpha + k_beta * beta

        x  += v * np.cos(th) * dt
        y  += v * np.sin(th) * dt
        th += omega * dt
        th  = wrap_angle(th)
        history.append([x, y, th])

    rho_hist.append(np.hypot(gx - x, gy - y))
    err_hist.append(abs(wrap_angle(gth - th)))

    return np.array(history), np.array(rho_hist), np.array(err_hist)


# ─────────────────────────────────────────────
# Demo: multiple start/goal poses
# ─────────────────────────────────────────────
DEG = np.pi / 180
cases = [
    ((0, 0, 0),          (4, 3,  90*DEG), "Start(0,0,0°) → Pose(4,3,90°)"),
    ((0, 0, 0),          (4, 3, 180*DEG), "Start(0,0,0°) → Pose(4,3,180°)"),
    ((0, 0, 180*DEG),    (4, 3,   0*DEG), "Start facing back → Pose(4,3,0°)"),
    ((0, 5, -90*DEG),    (5, 0,  45*DEG), "Start(0,5,-90°) → Pose(5,0,45°)"),
]


def draw_pose_arrow(ax, x, y, th, color='black', length=0.4, **kw):
    ax.annotate('', xy=(x + length*np.cos(th), y + length*np.sin(th)),
                xytext=(x, y),
                arrowprops=dict(arrowstyle='->', color=color, lw=2, **kw))


fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("P3 — Move-to-Pose Controller\n"
             "Green arrow = start pose, Red arrow = goal pose",
             fontsize=13, fontweight='bold')

for ax, (start, goal, title) in zip(axes.flatten(), cases):
    hist, rh, eh = move_to_pose(start, goal)

    ax.plot(hist[:, 0], hist[:, 1], 'b-', linewidth=2, label='Path')

    # Draw start and goal poses as arrows
    draw_pose_arrow(ax, start[0], start[1], start[2], color='green')
    ax.plot(start[0], start[1], 'go', markersize=10, label='Start')
    draw_pose_arrow(ax, goal[0], goal[1], goal[2], color='red')
    ax.plot(goal[0], goal[1], 'r*', markersize=14, label='Goal pose')

    # Draw robot heading along path
    for idx in np.linspace(0, len(hist)-1, 10, dtype=int):
        draw_pose_arrow(ax, hist[idx,0], hist[idx,1], hist[idx,2], color='navy', length=0.25)

    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(fontsize=8); ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.02, f"Steps: {len(hist)}  Time: {len(hist)*DT:.1f}s",
            transform=ax.transAxes, fontsize=8, color='gray')

plt.tight_layout()
plt.savefig("p3_move_to_pose.png", dpi=150)
plt.show()

# ─────────────────────────────────────────────
# Convergence plots: ρ and heading error
# ─────────────────────────────────────────────
fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(13, 5))
fig2.suptitle("P3 — Move-to-Pose Convergence", fontsize=12, fontweight='bold')

for (start, goal, title) in cases:
    hist, rh, eh = move_to_pose(start, goal)
    t = np.arange(len(rh)) * DT
    ax2a.plot(t, rh, label=title[:30], linewidth=1.5)
    ax2b.plot(t, np.degrees(eh), label=title[:30], linewidth=1.5)

ax2a.axhline(RHO_TOL, color='k', linestyle=':', linewidth=1)
ax2a.set_xlabel("Time (s)"); ax2a.set_ylabel("ρ — distance to goal (m)")
ax2a.set_title("Position error convergence")
ax2a.legend(fontsize=7); ax2a.grid(True, alpha=0.3)

ax2b.axhline(np.degrees(TH_TOL), color='k', linestyle=':', linewidth=1)
ax2b.set_xlabel("Time (s)"); ax2b.set_ylabel("Heading error |θ*−θ| (°)")
ax2b.set_title("Orientation error convergence")
ax2b.legend(fontsize=7); ax2b.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("p3_move_to_pose_convergence.png", dpi=150)
plt.show()

# ─────────────────────────────────────────────
# Gain sensitivity: k_beta effect
# ─────────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(8, 6))
for kb in [-0.5, -1.0, -1.5, -2.5]:
    hist, _, _ = move_to_pose((0, 0, 0), (4, 3, np.pi/2), k_beta=kb)
    ax3.plot(hist[:, 0], hist[:, 1], label=f'k_beta={kb}', linewidth=2)
ax3.plot(4, 3, 'r*', markersize=14)
draw_pose_arrow(ax3, 4, 3, np.pi/2, color='red')
ax3.set_title("P3 — Effect of k_beta on path shape", fontsize=11, fontweight='bold')
ax3.set_xlabel("x (m)"); ax3.set_ylabel("y (m)")
ax3.set_aspect('equal'); ax3.legend(); ax3.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("p3_kbeta_sensitivity.png", dpi=150)
plt.show()

# ─────────────────────────────────────────────
# Animation
# ─────────────────────────────────────────────
goal_anim  = (5, 4, np.pi/2)
hist, _, _ = move_to_pose((0, 0, 0), goal_anim)

fig4, ax4 = plt.subplots(figsize=(7, 7))
ax4.set_xlim(-1, 7); ax4.set_ylim(-1, 6)
ax4.set_aspect('equal'); ax4.grid(True, alpha=0.3)
ax4.set_title("P3 — Move-to-Pose Animation", fontsize=12, fontweight='bold')
draw_pose_arrow(ax4, goal_anim[0], goal_anim[1], goal_anim[2], color='red', length=0.6)
ax4.plot(*goal_anim[:2], 'r*', markersize=14, label='Goal pose (5,4,90°)')
ax4.plot(hist[0,0], hist[0,1], 'go', markersize=10, label='Start')
ax4.legend()

path_line3, = ax4.plot([], [], 'b-', linewidth=2)
robot_dot3, = ax4.plot([], [], 'bo', markersize=10)
time_text3  = ax4.text(0.02, 0.95, '', transform=ax4.transAxes, fontsize=10)
arr_obj     = [None]

def animate3(i):
    path_line3.set_data(hist[:i+1, 0], hist[:i+1, 1])
    robot_dot3.set_data([hist[i, 0]], [hist[i, 1]])
    if arr_obj[0]:
        arr_obj[0].remove()
    xr, yr, thr = hist[i]
    arr_obj[0] = ax4.annotate('', xy=(xr+0.4*np.cos(thr), yr+0.4*np.sin(thr)),
                               xytext=(xr, yr),
                               arrowprops=dict(arrowstyle='->', color='blue', lw=2))
    rho = np.hypot(goal_anim[0]-xr, goal_anim[1]-yr)
    th_err = abs(wrap_angle(goal_anim[2]-thr))
    time_text3.set_text(f"t={i*DT:.1f}s  ρ={rho:.2f}m  θ_err={np.degrees(th_err):.1f}°")
    return path_line3, robot_dot3, time_text3

anim3 = FuncAnimation(fig4, animate3, frames=len(hist), interval=30, blit=False)
anim3.save("p3_move_to_pose_anim.gif", writer='pillow', fps=25)
plt.show()

print("P3 complete. Saved: p3_move_to_pose.png, p3_move_to_pose_convergence.png, "
      "p3_kbeta_sensitivity.png, p3_move_to_pose_anim.gif")

print("""
=== P3 FUNCTION SPECIFICATION ===

move_to_pose(start, goal, k_rho, k_alpha, k_beta, k_final, v_max, rho_tol, th_tol, dt)

INPUT:
  start — (x0, y0, θ0)    initial pose
  goal  — (x*, y*, θ*)    target pose (position + orientation)

CONTROL LAW  (two phases):

  Phase 1 — Drive to position:
    ρ     = distance to goal
    λ     = bearing from robot to goal
    α     = wrap(λ - θ)          bearing error
    β     = wrap(θ* - λ)         final orientation correction
    v     = clip(k_rho * ρ, 0, v_max)
    ω     = k_alpha * α + k_beta * β

  Phase 2 — In-place rotation (when ρ < ρ_tol):
    v     = 0
    ω     = k_final * wrap(θ* - θ)

STABILITY CONDITIONS (Lyapunov):
    k_rho > 0,  k_alpha - k_rho > 0,  k_beta < 0

OUTPUT: pose history, distance history, heading-error history

KEY INSIGHT:
  k_beta controls HOW the robot arrives at the goal orientation.
  Without it (k_beta=0) the robot reaches the position but may need
  a large in-place rotation at the end. k_beta < 0 curves the path
  so the robot arrives already facing the right direction.
""")
