
<sup>This post discusses some ideas I've had for a while about using a physics prior to support learning in a world model. I was sort of chipping away at this slowly, but advances in AI coding assistants have meant I could develop a lot of this stuff much faster. So, please note that I've used AI extensively in this project.</sup>

So since my last post on [training a robot to walk](#/posts/training-gnoci-to-walk) I've redesigned, rebuilt and re-implemented the training, and have now got a robot that I'm much happier with.


<table style="width:100%; table-layout:fixed; border-collapse:collapse; border-spacing:0">
  <tr>
    <td style="width:32.55%; padding:0; border:0"><img src='/posts/world-models-with-xpbd-priors/gnoci-v2-cad.png' alt='' style="display:block; width:100%; height:auto; margin:0"></td>
    <td style="width:67.45%; padding:0; border:0"><img src='/posts/world-models-with-xpbd-priors/gnoci-v2-walking.gif' alt='' style="display:block; width:100%; height:auto; margin:0"></td>
  </tr>
</table>

The new walking policy also accepts commands, so I can control the robot to have it turn, strafe and occasionally (if I'm lucky) go backwards. It's not by any means perfect but it's pretty good all things considered. I'm going to write this up into its own post at some point, but first I want to talk about an idea I've been thinking about. My interest in walking robots is really motivated by my interest in world models. By world model here I mean a model of reality that's learnt from real data. In this case it would be a model that takes as input the current robot sensor readings and actions and then predicts as output future sensor readings. I've explored this idea in [this blog post](#/posts/rl-world-model) and also used it to train a robot dog to walk (to some degree) [in this blog post](#/posts/real-world-model-rl). Once you have such a world model then in principle you can train a policy inside of it.

My primary motivation for doing this is that it sidesteps a lot of the difficulties of sim2real. That is, the process of making your computer simulation of the robot good enough that policies trained in sim transfer to the real world robot. See [this blog post](#/posts/training-gnoci-to-walk) for some discussion of this idea. My experience of this process is that it's pretty hard to get right and takes a long time. In Gnoci-v2's case I managed to do so, but I simplified certain aspects, partly by borrowing simulation parameters from other people, but also by designing the robot to be as stable as possible and simple to model.

The problem with learning world models of an environment is that it's quite hard to do. RL in general is sort of quite hard to get right, and adding a large model that introduces its own source of error is not exactly desirable. The previous approach I'd taken was using RNN or transformer models as the backbone. These require embedding the inputs into a sequence of tokens and then predicting the next token in the sequence, in the exact same way these models can be used to learn language - except instead of words, the tokens represent states of the underlying system. My experience of this approach was that it worked to a degree, but these models weren't exactly ideal. In particular, transformers are designed for the long range dependencies common in language, whereas the physics of walking mostly depends on just the last state of the system.

The main two problems though were that 1. walking is fundamentally a physics problem and these models did not exhibit great physical realism, and 2. generality suffers, and world models trained on one set of data often do not generalise to unseen data. This problem is especially pronounced when we couple world models with RL algorithms, as these often seek to exploit inaccuracies in order to maximise rewards.

![Imagined World Model Rollout](/posts/rl-world-model/tssm-imagined-rollout.gif)

<sup>Transformer based world model of the DM Control Walker walk environment. Notice the physics transitions look unusual and the character slides on the floor.</sup>

## XPBD priors

In a [previous post](#/posts/XPBD-JAX-physics-engine) I briefly talked about the idea of training a world model on top of a physics based prior. The idea is that we can use structure and predictions from our prior knowledge of physical systems to inform the models we train. Doing so means they don't have to learn everything from scratch, and the physical realism we want is baked in from the start. In that post, I talk about a particle based dynamics system in which you represent the state of a system as a set of particles. These are evolved according to an inertial update rule and then moved back into acceptable states using predefined constraints. As an example, you might have a system of two particles and a constraint between them that says they must stay a distance $$d$$ from each other. The inertial update uses the previous particle positions to compute each particle's linear velocity and updates their positions correspondingly. The constraint step then moves each particle back to a position such that the distance between them is $$d$$. I go into a lot more detail in [XPBD-JAX-physics-engine](#/posts/XPBD-JAX-physics-engine), where I also introduce Tac, the JAX XPBD engine I built and that I use throughout this post.

![box falling](/posts/XPBD-JAX-physics-engine/box.gif)

There's a couple of nice aspects to this approach. Firstly, it's differentiable. Secondly, the system representation is just particles and constraints, which, to my mind, is quite elegant and simple. Thirdly, the inertial update and constraint step are completely separate. And fourthly, PBD is much more flexible than a lot of other physics systems. By representing bodies as collections of points with constraints between them, things like soft body physics become much simpler to model. Because of these reasons I chose [XPBD](https://matthias-research.github.io/pages/publications/XPBD.pdf) as the structure I'm going to use as a prior in a world model of the robot I'm building. Note also, there are other choices one could make to use as a prior, such as MuJoCo's JAX implementation (MJX), which is also end to end differentiable.

## Mapping between representations

In the case of Gnoci, we have a computer model built in CAD which we can extract the particle structure from. This is common for robots, especially any that are trained using RL in computer simulations. In particular, Gnoci has 6 degrees of freedom and is made up of a main body, 2 hips, 2 upper legs and 2 lower legs. The STL meshes for these components are made up of many points, and modelling all of them with our PBD system would be too expensive. Instead, we model each with a bounding box of 8 points. Each point in the box has a length constraint to every other point, which enforces the rigidity of each box. Next we add joints between boxes. To do this we need a fixed axis of rotation to measure the joint position with respect to. So we add a pair of points along this axis, derived from the STL, and tie them to both of the joined bodies using length constraints. Doing so means that as the bodies move, the joint axis moves with them in a consistent manner. The joint constraint itself then enforces the angle between the two bodies around that axis. In particular, by changing the set point of the joint (the enforced angle around the axis) we can model simple actuation between the joined bodies. Doing this for each component in Gnoci gives us an actuated frame. In order to model the floor contact dynamics we choose 4 points on the sole of each foot and give them each floor contact constraints. This means if they move beneath the floor they're pushed back up out of it, and their x, y movement is also scaled down to emulate friction.

The above is the state of the model in XPBD terms. It's all we need to predict the next XPBD state using the physics prior alone. However, we also need to be able to measure certain aspects of the state and enforce measurements taken from the real robot back onto the states. In particular, the robot observations are made up of joint positions, joint velocities, the gravity down vector (derived from a complementary filter on the robot's IMU), gyro readings in x, y and z, and finally time of flight (ToF) lidar measurements from the bottom of each foot to the floor. We need to be able to 1. map from the XPBD states to the observations and 2. map from observations of the real robot to XPBD states. Otherwise we can't train a policy that will work on the robot, and we can't get the targets to train the world model on.

In order to do this we just model each of the measured values as a constraint. In particular, the joint readings from an observation vector are enforced by setting the joint set point at that value. Running constraint sweeps will then update the model towards a configuration in which the joints are in the correct positions. The IMU readings are modelled by adding a set of particles oriented in a 3D frame at the IMU location on the robot and placing length constraints between each of them and the main body. Doing so means that as the body moves, those particles rotate with it in a consistent manner. From these you can then read off things like the gravity vector and the gyro values. In order to map from an observed value on the robot to the XPBD state, we also allow the IMU measurement to act as a constraint. So if we see that the robot has $$\theta$$ tilt in the x axis, we enforce $$\theta$$ tilt in the $$x$$ component of the IMU frame in the XPBD state. Finally, a similar approach can be used for the ToF sensors on the robot feet. Note that I chose to use ToF sensors rather than contact sensors here because contact signals are notoriously hard to learn from. While the feet are not in contact with the floor a contact sensor just reads zero, so there's no information about how close the foot is to touching down, whereas because ToF sensors measure the distance to the floor we get a continuous signal with or without contact. I haven't actually added ToF sensors to the robot hardware yet, so I'm not sure how feasible this is in practice.

![XPBD state](/posts/world-models-with-xpbd-priors/walk.png)

<sup>Illustration of Gnoci's XPBD state. The grey boxes are each rigid body, and the length constraints are visible as faint blue lines between each corner of the box and the joint axis points. The thick blue lines are the joint axes, the orange points and lines are the floor contact points, and the blue, orange and pink lines connected to a green dot in the centre of the main body are the IMU axes and location.</sup>

Note that the above means we can solve for most of the XPBD state but not all of it. In particular, while we get the z position of the robot from the ToF floor sensors, we don't know the true x and y position of the robot. Similarly, the robot's IMU gives us the gravity vector through the complementary filter, but it doesn't give us yaw. So when we enforce the measurement constraints to align the state with the robot observations we can't solve for these values explicitly, and instead they fall out of the XPBD model itself. Yaw can actually be resolved without drift using a magnetometer, or with drift by integrating the gyro (integrating noisy sensors causes error to compound). I haven't done that yet because it doesn't seem necessary.

Altogether, we can now take a rollout of robot sensor observations and evolve the XPBD state using the measurement constraints to get the training data, and vice versa, given any XPBD state that might occur we can easily measure the modelled observations from it.

## World model architecture

I took a similar approach to [VPD](https://arxiv.org/pdf/2312.05359) and [HD-VPD](https://arxiv.org/html/2406.19800v1), which use a mixture of transformer and graph neural network (GNN) based architectures to model dynamics on point clouds. In [VPD](https://arxiv.org/pdf/2312.05359) they extract a dense point cloud from a visual scene and then derive a sparse layer of abstract nodes from it, which they run a GNN on. In [HD-VPD](https://arxiv.org/html/2406.19800v1) they also add transformer layers with linear attention over all the nodes, which act to broadcast information globally rather than just the local effects of the GNN.

Because we have a much smaller set of particles than they do, 81 against 100K+, and because our particle structure is fixed, I've opted to use a transformer architecture with a learned attention bias per head and particle pair to help the model learn a fixed graph structure on the particles. Equally we could use a GNN and extract the graph from the constraints themselves, but learning the graph structure just seems slightly simpler. The model input is the XPBD state plus the actions. Each particle holds its current and previous positions, which we convert into $$p_i=(x_i, y_i, z_i, v_{i, x}, v_{i, y}, v_{i, z})$$, and for each of the 6 joints we take the current and previous action, $$a_i=(a_{t, i}, a_{t-1, i})$$. These are input as a sequence of tokens along with a sink token to help the transformer distribute attention, $$\{p_0, p_1, ..., p_{80}, a_0, ..., a_5, s_0\}$$. We embed each token using a linear layer, plus a type embedding (particle, action or sink) and a unique id embedding to help the model learn the graph structure in the data. In the tables below I refer to this particle transformer as the DiT.

The model itself is made up of 6 layers of the attention and MLP blocks typical in transformers. The difference is that each attention layer has an added learnable bias for each head and pair of tokens, which is added to the attention score between those tokens on that head prior to the softmax. This means if two particles are related in a specific manner, the model can essentially hard code attention between them. Also, the model takes the current state as input and predicts the next state, and attention is between particles rather than across time, so there's no causal mask like in transformers trained on sequential data.

![World model architecture](/posts/world-models-with-xpbd-priors/particle_dit_transformer_architecture.png)

## World model objective

So there's a few different approaches I wanted to try here. They're numbered to match the tables below.

1. __Observations, no physics__: As a baseline, just learn the dynamics on the observations directly. To do this I use a simple residual MLP with a width of 1024 and depth 4.
2. __Particles, no physics__: As a second baseline, learn the dynamics on the XPBD particle states with the DiT, but with no XPBD prior computed.
3. __Particles, constraints only__: Replace part of the XPBD system, in particular the inertial step, with the model. Because the constraint steps are differentiable, we can train through the model + constraint sweep pipeline. Doing so means the model only needs to learn the free motion of the particles (momentum, gravity and actuation), and the hard non-linear stuff, like keeping the bodies rigid, the joints connected and the feet out of the floor, is done by the constraints.
4. __Particles, coarse Tac prior__: The naive idea is to take the state of the system, compute the next XPBD state with Tac (inertial and constraint steps), and then give that to the model as a prior to predict the true next state. Doing so amounts to the model learning the residual error between the prior and the true next state. The idea would be that the model learns a correction to the prior.

I tested each of these. For simplicity, I'm training to fit to the MuJoCo simulation rather than on observations from the real robot. The training data was made up of collected rollouts of observations and actions, where the actions were taken from a pretrained PPO policy with and without OU noise. I used 900 rollouts of the clean policy actions, which is 88,990 transitions or ~30 minutes of robot time, and 2,700 rollouts of the perturbed policy, which is 258,305 transitions or ~85 minutes. I used one step pretraining to learn transitions and then 4 step self forcing, where the model is trained on rollouts that it generates from its own predictions, to expose it to its own errors and generate better rollouts.

There's really two main criteria: 1. do the resulting world models correctly model the walking physics they were trained on, and 2. do the trained world models correctly model out of distribution states that they've not seen before?

The models:

| # | model | one step |
|---|---|---|
| 1 | observation space, no physics | o' = o + m(o, a): the 20 raw MuJoCo sensor readings in and out (MLP, 8.5 M) |
| 2 | particles, no physics | s' = s + m(s, a) (DiT, 7.8 M) |
| 3 | particles, constraints only | s' = cs(s + m(s, a)): one 20 ms solve of lengths, hinges, floor contact and friction; no actuators, no inertia or gravity |
| 4 | particles, coarse Tac prior | s' = tac(s, a) + m(…): one 20 ms XPBD step (inertia, gravity, all constraints) as the prior |

### Held out training data

| model | readings, 1 step (clean \| stumbles) | readings, 50 steps (clean \| stumbles) | pose mm, 50 steps (clean \| stumbles) | MuJoCo replay, mm | MuJoCo closed loop, mm | speed, states/s |
|---|---|---|---|---|---|---|
| 1 obs, no physics | **0.56** \| **0.50** | **0.68** \| 2.50 | 17.4* \| 66.0* | 395 ± 13 | **397 ± 10** | **~5060**† |
| 2 particles, no physics | 1.12 \| 1.05 | 0.86 \| **1.16** | 19.4 \| **27.3** | 388 ± 7 | 344 ± 21 | 3142 |
| 3 particles, constraints | 1.13 \| 1.08 | 0.83 \| 1.93 | **16.8** \| 38.7 | **431 ± 18** | 395 ± 25 | 3000 |
| 4 particles, coarse prior | 1.07 \| 0.99 | 0.91 \| 2.06 | 24.9 \| 60.1 | 369 ± 11 | 311 ± 12 | 3007 |

<sup>\* Model 1 has no particles, so its pose figures, and its MuJoCo distances, come from a Tac state tracked to its predicted readings, which is used only for measurement. Its reading errors and falls are its own.<br>† Speed was measured on a version of model 1 with the same network, trained on readings from the tracked Tac state rather than the raw MuJoCo readings.</sup>

Each column tests the models in a different way. Readings, 1 step is the error in the robot's 20 sensor readings (gyro, gravity direction, joint angles, joint velocities and foot distance sensors) one control step (20 ms) after starting from a recorded state, compared with what MuJoCo's sensors actually reported. Each sensor's error is divided by how much that sensor varies over the test set, so a score of 1 means an error about as large as that sensor's normal spread, and lower is better. Readings, 50 steps is the same error after the model has run on its own for 50 steps (1 s), fed only the recorded actions and its own predictions, so it shows how errors build up over time rather than how good a single step is. Both are reported on two held-out test sets: clean, where the walking policy runs normally, and stumbles, where structured noise is added to its actions, so the robot stumbles and recovers in ways that are rarer in training. Pose, 50 steps is the average position error of the robot's 81 particles in millimetres after those same 50 steps, measured after removing the robot's overall position and heading. It captures errors in the robot's shape, tilt and height rather than in where it has walked. The two MuJoCo columns test whether the model can stand in for the simulator over a full 5 s walk (250 steps), averaged over 5 runs. In MuJoCo replay, the actions the policy chose in MuJoCo are played back in the model without feedback, and the column gives how far the modelled robot walks. In MuJoCo closed loop, the policy controls the robot inside the model, choosing each action from the model's predicted sensor readings, just as it would if the model were used to train or test a policy. For both, the robot walks 470 mm in MuJoCo itself, so closer to 470 is better. Closed loop is the harder test, since the model's errors change the policy's actions, which then feed back into the model. Finally, speed is how many next states the model predicts per second on a laptop GPU, at a batch of 1024 parallel robots, which sets how quickly it can generate experience for policy learning.

The two best models from above are the DiT model that replaces the inertial step but still uses the constraint sweep (model 3), and the raw observation model (model 1, i.e. the baseline):

<video src='/posts/world-models-with-xpbd-priors/cs_passive_sf4_closed_loop.mp4' title='Particle state constraints only model' autoplay loop muted playsinline style="width:100%"></video>

<sup>Model 3, particles with constraints only, in closed loop.</sup>

<video src='/posts/world-models-with-xpbd-priors/det_obs_raw_sf4_closed_loop.mp4' title='Raw observations model' autoplay loop muted playsinline style="width:100%"></video>

<sup>Model 1, raw observations, in closed loop.</sup>

Here is the constraints only particle model rendered as just the XPBD boxes and constraints:

<video src='/posts/world-models-with-xpbd-priors/blog_cs_passive_sf4.mp4' title='Particle state constraints only model XPBD states visualisation' autoplay loop muted playsinline style="width:100%"></video>

### OOD data

The test sets above come from the same walking policy the models were trained on, so they mostly check how well each model has learned that gait. A world model used for policy learning has to do more than that: as a policy improves, it tries actions the training data never contained, and the model has to keep predicting what would actually happen. To test this, we perturbed the policy's actions in four ways and applied each perturbation identically in MuJoCo and in every model, so the true outcome is known each time. Nominal leaves the actions unchanged, as a baseline. Small halves every action, so the robot shuffles on the spot instead of walking. Wide adds a fixed outward offset of about 10° at each hip, giving a stance about 60 mm wider than anything in the training data. In MuJoCo the robot still walks, only more slowly. White adds random noise to every action at every step, which makes the robot stumble; in one of the five MuJoCo runs it falls. Each condition was run 5 times for 5 s, and the question throughout is whether the model behaves the same way MuJoCo does.

| model | nominal: drift / readings | small: closed-loop distance (MuJoCo 6 mm) | wide (MuJoCo 0/5): falls · drift | white (MuJoCo 1/5): falls · readings |
|---|---|---|---|---|
| 1 obs, no physics | 244* / **0.63** | **9 mm** | **0/5 · 0/5** · **104*** | 4/5 · 1/5 · 19.6 |
| 2 particles, no physics | 143 / 1.22 | 62 mm | 5/5 · 5/5 ✗ · 1071 | 4/5 · 4/5 · 7.1 |
| 3 particles, constraints | **79** / 0.81 | 21 mm | **0/5 · 0/5** · 134 | **2/5** · 3/5 · **5.1** |
| 4 particles, coarse prior | 207 / 0.87 | 55 mm | **0/5 · 0/5** · 163 | 5/5 · 5/5 · 12.6 |

<sup>\* Model 1 has no particles, so its x, y position, and so its drift, comes from the Tac state tracked to its predicted readings.</sup>

Most columns use replay, where MuJoCo's perturbed actions are played back in the model without feedback, so model and simulator receive exactly the same inputs. For nominal, drift is how far, in millimetres, the modelled robot's position has wandered from MuJoCo's after 5 s, and readings is the sensor-reading error over the run, normalised by the spread of MuJoCo's nominal readings (lower is better for both). For small, the column gives how far the robot walks in closed loop, with the policy acting inside the model. MuJoCo's robot barely moves (6 mm), so a large distance means the model invents walking the robot cannot actually do. For wide, the column gives the number of runs out of 5 in which the model's robot falls, first in replay and then in closed loop, followed by the replay drift. MuJoCo never falls in this condition, so any fall here is a false prediction. For white, the column gives the same fall counts, compared with MuJoCo's single fall in five, followed by the reading error over the run, which shows how closely the model follows the stumbling motion. A fall is counted when the predicted gravity reading shows the body tilted more than 60° or the base drops below its minimum height, the same test the simulator uses.

<video src='/posts/world-models-with-xpbd-priors/ood_wide_seed1_det_grid.mp4' title='Comparison of wide stance gait policies in world models' autoplay loop muted playsinline style="width:100%"></video>

## Conclusion

So disappointingly, the observation based world model without the physics based prior performed as well as or better than any of the other models. It does have a slight advantage, as it's trained directly to minimise the error on the observations, which is what most of the metrics measure, whereas for the others the objective is computed in XPBD state space. But overall it's a faster and comparably performing model. Otherwise, the physics informed particle models generalised much better than the particle model without physics, which fell in every wide stance run. In particular, the constraint sweep seemed to be the key piece. Also not included in the above results are the one step pretrained models, which performed much worse. The majority of the gains came from self forcing.

I think the Tac state space is overkill for a problem of this size, hence why the MLP performs comparably. I think there are likely benefits to this approach if we were to scale up to many more structures and joints in a more complex scene. For instance, the particle states give a persistent representation of the scene, where the constraints stop objects from deforming or falling apart, which is often an issue in long world model rollouts. All that remains to be tested though.

## Adding in stochasticity

The above models are all deterministic in nature, but real world dynamics are often stochastic. As an extension of the above idea we can add in stochasticity using flow matching models. These model the uncertainty in different outcomes by transporting a tractable distribution to a target distribution.

I won't go into a lot of detail, but one of the things I like about them is how simple the flow matching objective is. The core idea is that you want to learn a vector field that transports a Gaussian distribution centred at 0 with variance 1 to the data distribution you're trying to learn. To compute the objective you first sample a point $$x$$ from the data distribution $$P$$, a point $$z\sim\mathcal{N}(0, 1)$$ and a value $$t$$ uniformly from $$[0, 1]$$. You compute $$x_t=(1-t)z + t x$$, and then minimise $$|v_{\theta}(x_t, t) - (x - z)|^2$$ with respect to $$\theta$$. By doing this you learn a vector field $$v_{\theta}(x_t, t)$$ that you can use to sample from the data distribution. To do so you just sample $$z\sim\mathcal{N}(0, 1)$$ and then integrate along $$v_{\theta}$$ from $$t=0$$ to $$t=1$$, and you should end up transporting $$z$$ to the data distribution.

I wanted to test the flow matching approach to world modelling as it struck me there's a nice feature of it. Namely, in the world model data we have sequences of highly correlated states, so instead of transporting a normal distribution to the distribution of states at step $$k$$, we could instead transport the step $$k-1$$ state to the distribution of states at step $$k$$. To do this, instead of sampling $$z$$ from a standard normal distribution, $$z\sim\mathcal{N}(0, 1)$$, you'd sample it from $$z\sim\mathcal{N}(s_{k-1}, \sigma)$$. This is sort of a nice framing, as the progression of a trajectory becomes a repeated application of the flow integration. In some sense you're filling in the gaps between discrete measured points in time.

This idea isn't a huge extension of the deterministic world model described above, but we do need to add a $$t$$ input to the model, as the vector field depends on the flow time as well as the position, $$v_{\theta}(x_t, t)$$. In order to mix in $$t$$ I've followed the adaLN-Zero approach taken in [Scalable Diffusion Models with Transformers](https://arxiv.org/pdf/2212.09748). Here, they first map $$t\in[0, 1]$$ to sinusoidal features at a set of exponentially spaced frequencies, which are then mapped to scale, shift and gate terms for each layer. The gates start at zero, so each layer starts off as the identity. Doing so allows the model to change how each layer behaves depending on where along the flow it's being evaluated.

![Flow World model architecture](/posts/world-models-with-xpbd-priors/particle_dit_flow_matching_adaln_zero.png)

Again I tested a few different ideas here. The first is no physics at all, just a flow model trained to transport previous states to current states. The second is the same model, but with physical errors corrected using the XPBD constraints, and only at test time. The 3rd and 4th models are each trained as corrections on XPBD priors, where the first uses a coarse single XPBD inertial step and constraint sweep, and the latter uses multiple smaller substeps.

| # | model | one step |
|---|---|---|
| F1 | no physics | s' = s + flow DiT |
| F2 | constraints only | F1 with its output projected by the passive solve (lengths, hinges, floor contact and friction), **at test time only**: the same weights, not trained through the solve |
| F3 | coarse Tac prior | one 20 ms XPBD step + flow DiT |
| F4 | fine Tac prior | Tac's full step (10 × 2 ms substeps, 20 sweeps each) + flow DiT |

### In distribution results

| model | particle error, 1 step, mm (clean / stumbles) | pose mm, 50 steps (clean \| stumbles) | MuJoCo replay, mm | MuJoCo closed loop, mm |
|---|---|---|---|---|
| F1 no physics | 4.46 / 4.51 | 23.3 \| 43.1 | 316 ± 32 | 241 ± 27 |
| F2 constraints (test time) | (as F1 before projection) | 33.5 \| 58.2 | **430 ± 45** | **416 ± 22** |
| F3 coarse prior | 4.47 / 4.50 | **22.3** \| **34.6** | 252 (seed 0 only) | 176 (seed 0 only) |
| F4 fine prior | **4.37** / **4.30** | 24.9 \| 50.5 | 373 ± 28 | 400 ± 34 |

The two best models were:

The fine grained physics prior (10 × 2 ms substeps, 20 constraint sweeps each) + flow model:

<video src='/posts/world-models-with-xpbd-priors/flow_fine_prior_polstruct_w256_d6_closed_loop.mp4' title='fine physics prior flow model' autoplay loop muted playsinline style="width:100%"></video>

The model trained without physics but with the constraint step tacked on afterwards:

<video src='/posts/world-models-with-xpbd-priors/flow_constraints_none@passive_closed_loop.mp4' title='no physics prior just constraints after training' autoplay loop muted playsinline style="width:100%"></video>

For comparison, below is the same model without the constraints.

<video src='/posts/world-models-with-xpbd-priors/flow_no_physics_polstruct_w256_d6_none_closed_loop.mp4' title='no physics prior' autoplay loop muted playsinline style="width:100%"></video>

### OOD results

| model | nominal: drift / readings | small: closed-loop distance (MuJoCo 6 mm) | wide (MuJoCo 0/5): falls · drift | white (MuJoCo 1/5): falls · readings |
|---|---|---|---|---|
| F1 no physics | 246 / 1.23 | 27 mm | 5/5 · 4/5 ✗ · 648 | 5/5 · 5/5 · 11.2 |
| F2 constraints (test time) | **100** / 1.32 | **19 mm** | 5/5 · 3/5 ✗ · 876 | 5/5 · 3/5 · 7.4 |
| F3 coarse prior | 275 / 1.23 | 33 mm | 1/5 · 2/5 · 348 | **1/5 · 1/5** · 2.6 |
| F4 fine prior | 193 / **1.10** | 27 mm | **0/5 · 0/5** · **173** | **1/5 · 0/5** · **2.4** |

Here I think the fine prior model comes out on top. The following shows the wide stance policy rollouts on each model:

<video src='/posts/world-models-with-xpbd-priors/ood_wide_seed1_flow_grid.mp4' title='Wide stance policy rollouts' autoplay loop muted playsinline style="width:100%"></video>

# Final thoughts

So it seems like training directly on observations is still the best approach for training world models of Gnoci, at least for the deterministic models (I didn't train an observation space flow model to compare against). The XPBD prior still has some benefits however. In particular, we can't compute rewards from Gnoci's observations alone, as they often require things like forward linear velocity, which isn't something we can obtain directly from the observations. Instead, using XPBD we can map to an estimate of Gnoci's state and compute the rewards from that.

There's a lot still to explore. The dataset I'm using is quite generous for something we want to collect from a real robot: 2 hours of rollouts is a lot of opportunities for the robot to break itself. So in a future post I'll definitely revisit this idea to see how these models perform on sparser data.
