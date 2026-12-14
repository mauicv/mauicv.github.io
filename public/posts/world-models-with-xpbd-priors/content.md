
<sup>This post discusses some ideas i've had for a while about using a physics prior to support learning in a world model. I was sort of chipping away at this slowly but advances in Code assisted AI have meant I could develop a lot of this stuff much faster. So, please note that I've used AI extensively in this project.</sup>

So since my last post on [training a robot to walk](#/posts/training-gnoci-to-walk) I redesigned, rebuilt and re-implemented the traing and have now got a robot that i'm much happier with.


<table style="width:100%; table-layout:fixed; border-collapse:collapse; border-spacing:0">
  <tr>
    <td style="width:32.55%; padding:0; border:0"><img src='/posts/world-models-with-xpbd-priors/gnoci-v2-cad.png' alt='' style="display:block; width:100%; height:auto; margin:0"></td>
    <td style="width:67.45%; padding:0; border:0"><img src='/posts/world-models-with-xpbd-priors/gnoci-v2-walking.gif' alt='' style="display:block; width:100%; height:auto; margin:0"></td>
  </tr>
</table>

This policy also accepts commands so I can control the robot to have it turn, strafe and occasionally (if i'm lucky) go backwards. Its not by any means perfect but its pretty good all things considered. I'm going to write this up into its own post at some point but first I want to talk about an idea I've been thinking about. My interest in walking robots is really motivated by my interest in world models. By world model here I mean a model of reality that's learnt from real data. In this case it would be a model that takes as input the current robot sensor readings and then predicts as output future sensor readings. I've explored this idea in [this blog post](#/posts/rl-world-model) and did also used it to train a robot dog to walk (to some degree) [in this blog post](#/posts/real-world-model-rl). Once you have such a world model then in prinicple you can train a policy inside of it.

My primary motivation to do this, is that it side steps a lot of the difficulties of sim2real. That is the process of making your computer simulation of the robot good enough that policies trained in sim transfer to the real world robot. See [this blog post](#/posts/training-gnoci-to-walk) for some discussion of this idea. My experience of this process is it that pretty hard to get right and takes a long time. In gnoci-v2's case i manged to do so but I simplified certain aspects. Partly by borrowing simulation parameters from other people, but also designing the robot to be as stable as possible and also simple to model.

The problem with learning world models of an environment is that it's quite hard to do. RL in general is sort of quite hard to get right and adding a large model that introduces its own source of error is not exactly desirable. The previouse approach i'd taken was using RNN or transformer models as the backbone. These require embedding the inputs into a sequence of tokens and then predicting the next token in a sequence in the exact same way these models can be used to learn language - except instead of words, the tokens represent states of the underlying system. My experience of this approach was that it worked to a degree but these models wheren't exactly ideal. In particular Transformers are designed for long range dependencies of the type common in language whereas the type of physics common in walking is typically mostly depedent on the last state of the system. 

The main two problems though was that 1. walking is fundamentally a physics problem and these models did not exhibit great physical realisim and 2. Generality suffers and world models trained on one set of data often do not generalise to unseen data. This problem is especially pronounced when we couple world models with RL algorithims, as these often seek to exploit inaccuracies in order to maximise rewards.

![Imagined World Model Rollout](/posts/rl-world-model/tssm-imagined-rollout.gif)

<sup>Trasnformer based world model of DM Control Walker walk environment. Notice the physics transistions look unusual and the character slides on the floor.</sup>

## XPBD priors

In a [previous post](#/posts/XPBD-JAX-physics-engine) I breifly talked about the idea of training a world model on top of a physics based prior. The idea is that we can use structure and predictions from our prior knowledge of physical systems to inform the models we teach, doing so means they don't have to learn everything from scratch and that physical realism we want is baked in to start with. In that post, I talk about a particle based dynamics system in which you represent the states of a system as a set of particles. These are evolved according to an inertial update rule and then reconfigured into acceptable states using predefined constraints. As an example you might have system of two particles and a constraint between them that says they must stay a distance $$d$$ from each other. The inertial update uses the previous particle posistions to compute each particles linear velocity and updates there posistion correspondingly. The constraint step then moves each particle back to a posistion such that the distnace between them is $$d$$. I go into a lot more detail in [XPBD-JAX-physics-engine](#/posts/XPBD-JAX-physics-engine).

![box falling](/posts/XPBD-JAX-physics-engine/box.gif)

Theres a couple of nice aspects to this approach. Firstly it's differentiable. Secondly the system representation is just particles and constraints, which, to my mind is quite elegent and simple. Third, the Inertial update and constraint step are completely seperate. And Fourth, PBD is much more flexible that other physics systems. By representing bodies as collections of points with constraints between them things like soft body physics become much simpler to model. Becuase of these reasons I chose a varaint of [XPBD](https://matthias-research.github.io/pages/publications/XPBD.pdf) as the structure i'm going to use as a prior in a world model that simulates the robot I'm building. By variant, I mean that wheras in [XPBD](https://matthias-research.github.io/pages/publications/XPBD.pdf) the authors give the particles orientations as well as posistions, i sidestep that and only encode posistions, doing so means oreintations arises out of relative posistions of particles rather than being a direct property of them. This means I can avoid a tun of confusing rotational matrices, quaternions etc but requires slightly clunky alterntaives i'll talk about in the represenations section next. Note also, there are other choices one could make to use as a prior such as MuJoCo's JAX implementation which is also end to end differentiable.

## Mapping between represenations

In the case of Gnoci, we have a computer model built in CAD which we can extract the particle structure from. This is common for robots especially any that are trained using RL in computer simulations. In particular Gnoci has 6 degrees of freedom and is made up of a main body, 2 hips, 2 upper legs and 2 lower legs. The STL meshes for these components are made up of many points and modelling all of them with our PBD system would be too expensive. Instead, we model each with a containing box of 8 points. Each point in the box has length constraints to each other point. Doing so enforces rigidity of each box. Next we add joints between boxes. To do this we need a fixed axis of rotation to compute the joint posistion with respect to. To do this we add a pair of points along this axis derived from the STL and fix them physically using length constraints to the joined pair of bodies. Doing so means as the bodys move the joint axis moves with them in a consistent manner. The joint constraint itself then enforces the angular posistion of each body to the axis. In particular by changing the set point of the joint (the enforced angle on the axis) we can model simple acutation between the joined bodies. Doing this for each component in gnoci gives us an actuated frame. In order to enforce the floor contact dynamics we choose 4 points on the sole of each foot and then give them each floor contact constraints. This means if they move beneath the floor they're pushed up out of it, and x, y movement is also scaled down to emulate friction. 

The above is the state of the model in XPBD terms. Its all we need to predict the next XPBD state using the physics prior alone. However we also need to be able to measure certain aspects of the state and enforce measurements taken from the real robot back onto the states. IN particular, the robot observations are made up of joint posistions, velcoityes, gravity down vector (dervied from a complementary filter on the robots imu), gyro readings in x,y and z and finally Time of flight lidar measurements from the bottom of each foot to the floor. We need to be able to 1. map from the xpbd states to the observations and 2. map from observations of the real robot to xpbd states. Otherwise we can't train a policy that will work on the robot and we can't get the targets to train the world model on.

In order to do this we just model each of the measured values as a constraint. In particular, the joint readings from an observation vector are just enforced by setting the joint set point at that value. Running constraint sweeps will then update the model towards a configureation in which the joints are in the correct posistions. The IMU readings are modeled by adding a set of particles oriented in a 3D frame at the IMU location of the robot and placing length constraints between each and the main body. Doing so means as the body moves those particles rotate in a consistent manner. From these you can then read things like the gravity vector and the gyro values. In order to map from a observed value on the robot to the xpbd state we also allow the IMU measurement to act as a constraint. So if we see that the robot has $$\theta$$ tilt in the x axis, we enforce $$\theta$$ tilt in the $$x$$ frame component of the IMU site in the xpbd frame. Finally a similar approach can be done with the ToF sensors on the robot feet. Note that, I chose to use ToF sensors rather than contact sensors here becuase contact dynamics are notoriously bad to learn from. This is becuase while the feet are not in contact with the floor the gradient information is zero, whereas becuase ToF measure the distance to the floor we get a continuous gradient signal with or without contact. I havn't acutally added ToF sensors on the robot hardware yet so i'm not sure how feasble this is in practice.

![XPBD state](/posts/world-models-with-xpbd-priors/walk.png)

<sup>Illustation of Gnoci's XPBD state. The grey boxes are each rigid body, the length constraints are visable as faint blue lines between each corner of the box and the joint axis points. The thick blue lines are the joint axis, the orange points and lines are the floor contact points and the blue, orange and pink lines connected to a green dot in the center of the main body is the IMU axis and location.</sup>

Note that the above means we can solve for most of the XPBD state but not all, in particular while we get the z posistion of the robot from the ToF floor sensors we don't know the true x and y position of the robot. Similarly the Robot IMU gives us the gravity vector through the complementary filter however it doesn't give us yaw, so the when we enforce the measurement constraints to align the state with the robot observations we can't solve these values explicity, and instead they fall out of the xpbd model itself. Yaw can actually be resolved without drift using a magnometer or with drift by integrating the gyro (Integrating noisy sensors cuases error to compound). I havn't done that yet becuase it doesn't seem nessisery.

Altogether we can now take a rollout of robot sensor observations and then evolve the xpbd state using the measurement constriants to get the training data and vise versa we given any xpbd state that might occure we can easily measure the modelled observations from this state.

## World model archetcure

Motivated by [VPD](https://arxiv.org/pdf/2312.05359) and [HD-VPD](https://arxiv.org/html/2406.19800v1) who use a mixture of transformer and Graph neural network based archetectures to model dynamics on point clouds I took a similar approach. In [VPD](https://arxiv.org/pdf/2312.05359) they extract a dense point cloud from a visual scene and then derive a sparse layer of abstract nodes from this layer which they learn a GNN on. In [HD-VPD](https://arxiv.org/html/2406.19800v1) they also add a transformer layer with linear attention over all the nodes which acts to broadcast data globaly rather than just the local effects of the GNN. 

Becuase we have a much smaller set of particles than they do, 81 agaisnt 100K+ and becuase our particle structure is fixed, I've opted to use a Transformer archetecture with a learned attentional bias per head and particle pair to help the model learn a fixed graph structure on the particles. Equally we could use a GNN and extract the graph from the constraints themselves but learning the graph structure just seems slighlty simpler. The XPBD state is a collection of particles and actions, each particle holds its current and previous posistions which we convert this into $$p_i=(x_i, y_i, z_i, v_{i, x}, v_{i, y}, v_{i, z})$$, the actions are the current and previous action, $$a_i=(a_{t, i}, a_{t-1, i})$$. These are input as a sequence of tokens along with a sink token to help the transformer distribute attention. $$\{p_0, p_1, ..., p_n, a_0, ..., a_6, s_0\}$$. We embed each token using a linear layer as well as a type embedding for (particle, action and sink) and a unqiue id embedding to help the model learn the graph structure in the data.

The model itself is made up of 6 layers of attention and mlp layers typical in transformers. The differences are that the attention layer has an added learnable bias for each head and pair of particles which which is added to the attention score between those particles on the head prior to the softmax. This means if two particles are related in a specific manner the model can essentially hard code attention between them. Also the model is taking as input the current state and predicting the next state and attention is between particles so theres no cuasality mask as per trasnformers trained on sequential data.

![World model architecture](/posts/world-models-with-xpbd-priors/particle_dit_transformer_architecture.png)

## World model Objective

So theres a couple of different approches I wanted to try here. 

1. __1__: The naive idea is to take the state of the system, compute the next xpbd state (inertial and constraint steps) and then give that to the model as a prior to predict the true next state. Doing so amounts to the model learning a residual error between the prior and the next state. The idea would be that the model learns a correction to the prior. 
2. __2__: The other approach is to replace a part of the XPBD system, in particular the inertial step. becuase the constraint steps are differntiable we can learn through the model + constraint sweep pipeline. Doing so means the model just needs to learn linear dynamics and the hard non-linear stuff is done by the constraints.
3. __3__: As a baseline, just learn the physics on the states with no XPBD prior computed
4. __4__: As a second baseline, just learn the physics on the observations directly. To do this I use a simple residual MLP with a width of 1024 and depth 4.

I tested each of these. For simplicity, i'm training to fit to the Mujoco simulation rather than on observations from the real robot. The training data was made up of collected rollouts of observations and actions where actions where taken from a pretrained PPO policy with and without OU noise. I used 900 rollouts of the clean policy actions which is 88,990 transistions or ~ 30 minutes of robot time and 2,700 rtollouts of the perturbed policy which is 258,305 transistions or ~ 85 min. I used one step pretraining to learn transistions and then 4 step self forcing fo expose the models to its own biases and generate better rollouts.

There's really two main criterion. 1. Do the resulting world models correctly model the walking physics they where trained on and 2. Do the trained world models correctly model out of distribution states that they've not seen berfore.  

The models:

| # | model | one step |
|---|---|---|
| 1 | observation space, no physics | o' = o + m(o, a): the 20 raw MuJoCo sensor readings in and out (MLP, 8.5 M) |
| 2 | particles, no physics | s' = s + m(s, a) (DiT, 7.8 M) |
| 3 | particles, constraints only | s' = cs(s + m(s, a)): one 20 ms solve of lengths, hinges, floor contact and friction; no actuators, no inertia or gravity |
| 4 | particles, coarse tac prior | s' = tac(s, a) + m(…): one 20 ms XPBD step (inertia, gravity, all constraints) as the prior |

### Held out training data

| model | readings, 1 step (clean \| stumbles) | readings, 50 steps (clean \| stumbles) | pose mm, 50 steps (clean \| stumbles) | MuJoCo replay, mm | MuJoCo closed loop, mm | speed, states/s |
|---|---|---|---|---|---|---|
| 1 obs, no physics | **0.56** \| **0.50** | **0.68** \| 2.50 | 17.4* \| 66.0* | 395 ± 13 | **397 ± 10** | **~5060**† |
| 2 particles, no physics | 1.12 \| 1.05 | 0.86 \| **1.16** | 19.4 \| **27.3** | 388 ± 7 | 344 ± 21 | 3142 |
| 3 particles, constraints | 1.13 \| 1.08 | 0.83 \| 1.93 | **16.8** \| 38.7 | **431 ± 18** | 395 ± 25 | 3000 |
| 4 particles, coarse prior | 1.07 \| 0.99 | 0.91 \| 2.06 | 24.9 \| 60.1 | 369 ± 11 | 311 ± 12 | 3007 |

Each column tests the models in a different way. Readings, 1 step is the error in the robot's 20 sensor readings (gyro, gravity direction, joint angles, joint velocities and foot distance sensors) one control step (20 ms) after starting from a recorded state, compared with what MuJoCo's sensors actually reported. Each sensor's error is divided by how much that sensor varies over the test set, so a score of 1 means an error about as large as that sensor's normal spread, and lower is better. Readings, 50 steps is the same error after the model has run on its own for 50 steps (1 s), fed only the recorded actions and its own predictions, so it shows how errors build up over time rather than how good a single step is. Both are reported on two held-out test sets: clean, where the walking policy runs normally, and stumbles, where structured noise is added to its actions, so the robot stumbles and recovers in ways that are rarer in training. Pose, 50 steps is the average position error of the robot's 81 particles in millimetres after those same 50 steps, measured after removing the robot's overall position and heading. It captures errors in the robot's shape, tilt and height rather than in where it has walked. The two MuJoCo columns test whether the model can stand in for the simulator over a full 5 s walk (250 steps), averaged over 5 runs. In MuJoCo replay, the actions the policy chose in MuJoCo are played back in the model without feedback, and the column gives how far the modelled robot walks. In MuJoCo closed loop, the policy controls the robot inside the model, choosing each action from the model's predicted sensor readings, just as it would if the model were used to train or test a policy. For both, the real robot walks 470 mm in MuJoCo, so closer to 470 is better. Closed loop is the harder test, since the model's errors change the policy's actions, which then feed back into the model. Finally, speed is how many next states the model predicts per second on a laptop GPU, at a batch of 1024 parallel robots, which sets how quickly it can generate experience for policy learning.

The two best models from above are the raw observation model (i.e. the baseline) and the Dit model that replaces the inertial step but still utilizes the constraint sweep:

<video src='/posts/world-models-with-xpbd-priors/cs_passive_sf4_closed_loop.mp4' title='Particle state constraints only model' autoplay loop muted playsinline style="width:100%"></video>

<video src='/posts/world-models-with-xpbd-priors/det_obs_raw_sf4_closed_loop.mp4' title='Raw observations model' autoplay loop muted playsinline style="width:100%"></video>

Here is the constraint sweep only particle state space model rendered just as the XPBD boxs and constraints. 

<video src='/posts/world-models-with-xpbd-priors/blog_cs_passive_sf4.mp4' title='Particle state constraints only model XPBD states visualisation' autoplay loop muted playsinline style="width:100%"></video>

### OOD data

The test sets above come from the same walking policy the models were trained on, so they mostly check how well each model has learned that gait. A world model used for policy learning has to do more than that: as a policy improves, it tries actions the training data never contained, and the model has to keep predicting what would actually happen. To test this, we perturbed the policy's actions in five ways and applied each perturbation identically in MuJoCo and in every model, so the true outcome is known each time. Nominal leaves the actions unchanged, as a baseline. Small halves every action, so the robot shuffles on the spot instead of walking. Wide adds a fixed outward offset of about 10° at each hip, giving a stance about 60 mm wider than anything in the training data. In MuJoCo the robot still walks, only more slowly. White adds random noise to every action at every step, which makes the robot stumble; in one of the five MuJoCo runs it falls. Each condition was run 5 times for 5 s, and the question throughout is whether the model behaves the same way MuJoCo does.

| model | nominal: drift / readings | small: closed-loop distance (MuJoCo 6 mm) | wide (MuJoCo 0/5): falls · drift | white (MuJoCo 1/5): falls · readings |
|---|---|---|---|---|
| 1 obs, no physics | 244* / **0.63** | **9 mm** | **0/5 · 0/5** · **104*** | 4/5 · 1/5 · 19.6 |
| 2 particles, no physics | 143 / 1.22 | 62 mm | **5/5 · 5/5** ✗ · 1071 | 4/5 · 4/5 · 7.1 |
| 3 particles, constraints | **79** / 0.81 | 21 mm | **0/5 · 0/5** · 134 | **2/5** · 3/5 · **5.1** |
| 4 particles, coarse prior | 207 / 0.87 | 55 mm | **0/5 · 0/5** · 163 | 5/5 · 5/5 · 12.6 |

Most columns use replay, where MuJoCo's perturbed actions are played back in the model without feedback, so model and simulator receive exactly the same inputs. For nominal, drift is how far, in millimetres, the modelled robot's position has wandered from MuJoCo's after 5 s, and readings is the sensor-reading error over the run, in the same normalised units as the earlier table (lower is better for both). For small, the column gives how far the robot walks in closed loop, with the policy acting inside the model. MuJoCo's robot barely moves (6 mm), so a large distance means the model invents walking the robot cannot actually do. For wide, the column gives the number of runs out of 5 in which the model's robot falls, first in replay and then in closed loop, followed by the replay drift. MuJoCo never falls in this condition, so any fall here is a false prediction. For white, the column gives the same fall counts, compared with MuJoCo's single fall in five, followed by the reading error over the run, which shows how closely the model follows the stumbling motion. For OU, every MuJoCo run ends in a fall, so the column only checks that the model predicts the fall too. A fall is counted when the predicted gravity reading shows the body tilted more than 60° or the base drops below its minimum height, the same test the simulator uses.

<video src='/posts/world-models-with-xpbd-priors/ood_wide_seed1_det_grid.mp4' title='Comparison of wide stance gait policies in world models' autoplay loop muted playsinline style="width:100%"></video>

## Conclusion

So disapointingly, the observation based world model without the physics based prior performed as good or better than any of the other models. It does have a slight advantage as its trained directly to minimize the observations whereas for the others the objectsive is computed within xpbd state space, but overall its a faster and comparably performing model. Otherwise, the physics informed models absolutely performed better than the no physics models. In particular the constraint sweep seemed to be the key piece. Also not included in the above results is the pretraining one step models which performed much worse. The majority of gains came from self forcing.

I think the tac state space is overkill for this size of problem hence why the MLP performs comparably. I think there are likely benifits to this approach if we where to scale up to many more structures and joints in a more complex scene, for instence the particle states become a persistent represenation of the scene that can't drift which is often an issue in long world model rollouts. All that remains to be tested though.

## Adding in stochastisity

The above models are all determinisitic in nature but real world dynamics are often stochastic. As an extention of the above idea we can add in stochastistiy using flow matching models. These model the uncertianties in different outcomes by transporting a tractable distrubution to a target distribution.

I won't go into a lot of detail but one of the things i like about them is how simple the flow matching objective is. The core idea is that you want to learn a vector feild that transports a guassian distrubution centered at 0 with variance 1, to the data distribution yopur trying to learn. To compute the objective you first sample a point $$x$$ from the data distribution $$P$$, a point $$z\sim\mathcal{N(0, 1)}$$ and a value $$t$$ uniformlyu from $$[0, 1]$$. You compute $$x_t=(1-t)z + t x$$, and then minimise $$|v_{\theta}(x_t, t) - (x - z)|^2$$ with respect to $$\theta$$. By doing this you learn a vector feild $$v_{\theta}(x_t, t)$$ that you can use to sample from the data distribution. To do so you just sample from $$z\sim\mathcal{N(0, 1)}$$ and then integrate with respect to $$v$$ and you should end up transporting $$z$$ to the data distribution.

I wanted to test the flow matching approach to world modeling as it struck me there's a nice features of it. Namely, in the world model data we have sequences of highly correlated states and so instead of transporting a normal distribution to the distribution at time $$t$$ we could instead transport the time $$t-1$$ distribution of states to the time $$t$$ distribution of states. To do this instead of sampling $$z$$ from a normal disitrbuion, $$z\sim\mathcal{N(0, 1)}$$, you'd sample it from $$z\sim\mathcal{N(s_{t-1}, \sigma)}$$. This is sort of a nice framing as the progression of a trajectory becomes a repeated application of the flow integration, in some sense your filling in the gaps between discrete measured points in time.

This idea isn't a huge extension of the deterministic world model described above but we do need to add in a $$t$$ input to the model as the vector feild is dependent on time and posistion $$v_{\theta}(x_t, t)$$. In order to mix in $$\tau$$ I've followed the AdaLNZero approach taken in [Scalable Diffusion Models with Transformers](https://arxiv.org/pdf/2212.09748). Here, they first map the $$t\in[0, 1]$$ to a exponetially distributed set of frequencies which are then mapped into scaling, bias and gait terms for each layer. Doing so allows the model to focus and scale its changes the timestep the vector feild is being computed at.

![Flow World model architecture](/posts/world-models-with-xpbd-priors/particle_dit_flow_matching_adaln_zero.png)

Again I tested a couple of different ideas here, the first is no physics at all just a flow model trained to trasnport previous states to current states. the second use is the same model but corrects physical errors using the XPBD constraints. The 3rd and 4th models each train as corrections on XPBD priors but where the first is a coarse single XPBD inerital step and constrain sweep, the latter is multiple such steps.

| # | model | one step |
|---|---|---|
| F1 | no physics | s' = s + flow DiT |
| F2 | constraints only | F1 with its output projected by the passive solve (lengths, hinges, floor contact and friction), **at test time only**: the same weights, not trained through the solve |
| F3 | coarse tac prior | one 20 ms XPBD step + flow DiT |
| F4 | fine tac prior | tac's full step (10 × 2 ms substeps, 20 sweeps each) + flow DiT |

### In data distribution results:

| model | particle error, 1 step, mm (clean / stumbles) | pose mm, 50 steps (clean \| stumbles) | MuJoCo replay, mm | MuJoCo closed loop, mm |
|---|---|---|---|---|
| F1 no physics | 4.46 / 4.51 | 23.3 \| 43.1 | 316 ± 32 | 241 ± 27 |
| F2 constraints (test time) | (as F1 before projection) | 33.5 \| 58.2 | **430 ± 45** | **416 ± 22** |
| F3 coarse prior | 4.47 / 4.50 | **22.3** \| **34.6** | 252 (seed 0 only) | 176 (seed 0 only) |
| F4 fine prior | **4.37** / **4.30** | 0.96 \| 1.89 | 24.9 \| 50.5 | 373 ± 28 | 400 ± 34 |

The two best models where:

The fine grain physics prior (10 x 2ms substeps, 20 constraint sweeps each) + flow model:

<video src='/posts/world-models-with-xpbd-priors/flow_fine_prior_polstruct_w256_d6_closed_loop.mp4' title='fine physics prior flow model' autoplay loop muted playsinline style="width:100%"></video>

The model trained without physics but with the constraint step pinned on afterwards:

<video src='/posts/world-models-with-xpbd-priors/flow_constraints_none@passive_closed_loop.mp4' title='no physics prior just constraints after training' autoplay loop muted playsinline style="width:100%"></video>

For comparison below is the above model without the constraints.

<video src='/posts/world-models-with-xpbd-priors/flow_no_physics_polstruct_w256_d6_none_closed_loop.mp4' title='no physics prior' autoplay loop muted playsinline style="width:100%"></video>

### OOD distribution results:

| model | nominal: drift / readings | small: closed-loop distance (MuJoCo 6 mm) | wide (MuJoCo 0/5): falls · drift | white (MuJoCo 1/5): falls · readings |
|---|---|---|---|---|
| F1 no physics | 246 / 1.23 | 27 mm | **5/5 · 4/5** ✗ · 648 | 5/5 · 5/5 · 11.2 |
| F2 constraints (test time) | **100** / 1.32 | **19 mm** | **5/5 · 3/5** ✗ · 876 | 5/5 · 3/5 · 7.4 |
| F3 coarse prior | 275 / 1.23 | 33 mm | 1/5 · 2/5 · 348 | **1/5 · 1/5** · 2.6 |
| F4 fine prior | 193 / **1.10** | 27 mm | **0/5 · 0/5** · **173** | **1/5 · 0/5** · **2.4** |

Here I think the fine prior model comes out on top. The following shows the wide stance policy rollouts on each model:

<video src='/posts/world-models-with-xpbd-priors/ood_wide_seed1_flow_grid.mp4' title='Wide stance policy rollouts' autoplay loop muted playsinline style="width:100%"></video>

# Final thoughts

So it seems like training directly on observations is still the best approach for training world models of Gnoci. The xpbd prior still has some benifites however, in particular we can't obtain rewards from observations of Gnoci's state alone. Instead using xpbd we can map to an estimaate of gnoci's state and compute the rewards from that which often require things like linear forwards velcity. These are not things we can obtain directly from the observations.

Theres a lot still to explore, the dataset i'm using is quite generous for something we want to collect from a real robot. 2hr of rollouts is a lot of opertunities for the robot to break itself. So in a future post i'll defiently revisit this idea to see how these models perform on sparser data.