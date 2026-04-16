import os
import time
import cv2
import gymnasium as gym
import numpy as np

from stable_baselines3 import A2C
from stable_baselines3.common.evaluation import evaluate_policy


MODEL_PATH = "cartpole_a2c_model"


def put_label(frame, text, x, y):
    # black background box + white text like your sample
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cv2.rectangle(frame, (x - 10, y - h - 12), (x + w + 10, y + 10), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)


def train_model():
    env = gym.make("CartPole-v1")
    model = A2C(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=7e-4,
        gamma=0.99,
        n_steps=16,
        ent_coef=0.0,
        vf_coef=0.25,
        device="auto",
    )

    # train in chunks until performance is strong enough
    chunks = [20_000, 20_000, 20_000, 20_000, 20_000]
    total = 0

    for chunk in chunks:
        model.learn(total_timesteps=chunk, reset_num_timesteps=False)
        total += chunk

        eval_env = gym.make("CartPole-v1")
        mean_reward, std_reward = evaluate_policy(
            model, eval_env, n_eval_episodes=20, deterministic=True
        )
        print(f"After {total} steps of training -> mean reward: {mean_reward:.1f} ± {std_reward:.1f}")
        eval_env.close()

        # 300+ is enough for your rubric; use margin for safety
        if mean_reward >= 400:
            break

    model.save(MODEL_PATH)
    env.close()
    print(f"Saved trained model to {MODEL_PATH}.zip")


def record_live_demo():
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    model = A2C.load(MODEL_PATH)

    episode_num = 1
    obs, info = env.reset()
    timestep = 0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        timestep += 1

        frame = env.render()  # RGB frame from gymnasium
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        put_label(frame, f"Episode: {episode_num}", 20, 55)
        put_label(frame, f"Timestep: {timestep}", 20, 125)

        cv2.imshow("CartPole Policy Gradient Demo", frame)

        # ~30 fps playback
        key = cv2.waitKey(33) & 0xFF
        if key == ord("q"):
            break

        if terminated or truncated:
            print(f"Episode {episode_num} finished at timestep {timestep}")
            episode_num += 1
            obs, info = env.reset()
            timestep = 0

    env.close()
    cv2.destroyAllWindows()


def main():
    if not os.path.exists(MODEL_PATH + ".zip"):
        print("No saved model found. Training a new one...")
        train_model()
    else:
        print("Found existing model. Skipping training.")

    print("\nStarting live demo window.")
    print("Press 'q' to quit the demo window.")
    record_live_demo()


if __name__ == "__main__":
    main()
