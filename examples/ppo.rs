use std::time::Instant;

use jacobi::nn::rl::{gae_advantages, gather_token_log_probs, ppo_clipped_loss};
use jacobi::nn::{Linear, log_softmax_axis, mse_loss};
use jacobi::prelude::*;

#[module]
#[derive(Clone)]
struct ActorCritic {
    fc1: Linear,
    fc2: Linear,
    policy_head: Linear,
    value_head: Linear,
}

impl ActorCritic {
    fn new(obs_dim: usize, hidden: usize, num_actions: usize) -> Self {
        Self {
            fc1: Linear::new(obs_dim, hidden),
            fc2: Linear::new(hidden, hidden),
            policy_head: Linear::new(hidden, num_actions),
            value_head: Linear::new(hidden, 1),
        }
    }

    fn forward(&self, obs: &Tensor) -> (Tensor, Tensor) {
        let h = self.fc2.forward(&self.fc1.forward(obs).tanh()).tanh();
        let logits = self.policy_head.forward(&h);
        let value = self.value_head.forward(&h).squeeze(obs.ndim() - 1);
        (logits, value)
    }
}

fn synthetic_env_rewards(obs: &Tensor, actions: &Tensor) -> Tensor {
    let target_action = obs
        .slice_axis(2, 0, 1)
        .squeeze(2)
        .gt_scalar(0.0)
        .to_dtype(Dtype::I32);
    let act_i32 = actions.to_dtype(Dtype::I32);
    let matched = act_i32.eq_tensor(&target_action).to_f32();
    matched * 2.0 - 1.0
}

fn main() -> Result<()> {
    manual_seed(42);
    let batch = 32;
    let horizon = 16;
    let obs_dim = 8;
    let hidden = 64;
    let num_actions = 4;
    let ppo_epochs = 4;
    let iterations = 15;

    let mut model = ActorCritic::new(obs_dim, hidden, num_actions);
    let mut opt = AdamW::new(&model, 3e-3);

    let rollout_fn = jit(|(m, obs): (ActorCritic, Tensor)| {
        let (logits, values) = m.forward(&obs);
        let actions = logits.sample_temperature(1.0);
        let old_lp = gather_token_log_probs(&logits, &actions);
        let rewards = synthetic_env_rewards(&obs, &actions);
        let dones = Tensor::zeros(&[batch, horizon]);
        let bootstrap = Tensor::zeros(&[batch]);
        let (adv, ret) = gae_advantages(&rewards, &values.detach(), &dones, &bootstrap, 0.99, 0.95);
        let adv_norm = (&adv - adv.mean()) / (adv.std() + 1e-6);
        (
            actions,
            old_lp.detach(),
            adv_norm.detach(),
            ret.detach(),
            rewards.mean(),
        )
    });

    let ppo_update = jit(
        |(m, o, obs, actions, old_lp, adv, ret): (
            ActorCritic,
            AdamW<ActorCritic>,
            Tensor,
            Tensor,
            Tensor,
            Tensor,
            Tensor,
        )| {
            for_loop(
                ppo_epochs,
                (m, o, Tensor::scalar(0.0)),
                |_, (mut m, mut o, _)| {
                    let (loss, grads) = value_and_grad(
                        |p: ActorCritic| {
                            let (logits, values) = p.forward(&obs);
                            let lp = gather_token_log_probs(&logits, &actions);
                            let pg_loss = ppo_clipped_loss(&lp, &old_lp, &adv, None, 0.2);
                            let vf_loss = mse_loss(&values, &ret);
                            let all_lp = log_softmax_axis(&logits, 2);
                            let probs = all_lp.exp();
                            let entropy = -(&probs * &all_lp).sum_axis(2).mean();
                            pg_loss + vf_loss * 0.5 - entropy * 0.01
                        },
                        &m,
                    );
                    o.step(&mut m, &grads);
                    (m, o, loss)
                },
            )
        },
    );

    println!(
        "Actor-Critic PPO with GAE (batch={batch}, horizon={horizon}, {} params) on {}",
        model.num_params(),
        backend_name()?
    );

    let t0 = Instant::now();
    let mut first_reward = 0.0;
    let mut last_reward = 0.0;
    let mut last_loss = 0.0;
    for iter in 0..iterations {
        let obs = randn(&[batch, horizon, obs_dim]);
        let (actions, old_lp, adv, ret, mean_r) = rollout_fn.call((model.clone(), obs.clone()))?;
        let r_val = mean_r.item()?;
        if iter == 0 {
            first_reward = r_val;
        }
        last_reward = r_val;
        let (nm, no, loss) = ppo_update.call((model, opt, obs, actions, old_lp, adv, ret))?;
        model = nm;
        opt = no;
        last_loss = loss.item()?;
        assert!(last_loss.is_finite());
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "  PPO ({iterations} iters x {ppo_epochs} epochs): mean reward {first_reward:.4} -> {last_reward:.4}, final loss={last_loss:.4} ({:.1} iters/s)",
        iterations as f64 / dt.max(1e-9)
    );
    Ok(())
}
