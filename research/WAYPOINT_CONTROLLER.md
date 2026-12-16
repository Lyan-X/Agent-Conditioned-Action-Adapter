# Waypoint controller and release guard

G6 direct action chunks failed in the first closed-loop pilot. G7 predicts a sequence of Cartesian waypoints and gripper logits. A shared Cartesian servo converts the waypoints to normalized seven-dimensional actions. Each policy receives the same RGB view and proprioception. The context is fixed at the initial agent handoff.

## Training

For each scripted expert phase, recover the Cartesian goal from unsaturated coordinates of the recorded action and end-effector position. At a phase boundary the first action belongs to the preceding phase. For each coordinate,

\[
g_j = \operatorname{median}_{t\in \mathcal{I}_j}(p_{t,j}+0.05 a_{t,j}),
\qquad |a_{t,j}|<0.999 .
\]

The recovered goals reproduce the recorded expert translation to a mean absolute error below 0.01. The adapter predicts eight normalized goals and gripper logits. The loss is masked goal MSE plus 0.15 times binary gripper cross-entropy. Goal centering and scaling are stored in the checkpoint. The servo uses clipped Cartesian displacement divided by 0.05, zero rotation and the predicted gripper command. The rollout executes one step and replans.

The expert phase labels and simulator object poses are used to produce training targets. They are absent from policy inputs. Model selection uses validation loss. The same seed, splits, optimizer and training budget are used for every interface. Parameter counts differ with context representation.

## Shared release controller

The initial waypoint policy could hold the gripper closed after reaching the destination. A shared controller releases after at least 12 commanded closed steps, 0.06 m of horizontal transport, 0.045 m of descent from the observed peak and three consecutive predicted waypoint errors at most 0.025 m. Once triggered it keeps the gripper open. It uses end-effector state and predicted actions, with no object pose. A no-guard ablation tests its effect. The thresholds were selected during validation diagnostics and are fixed for the reported comparison.

This controller adds task-specific assumptions about lifting and placing. It can mask differences in learned gripper behavior. Stable success requires the placement predicate and an open command for ten consecutive checks under one-step replanning.
