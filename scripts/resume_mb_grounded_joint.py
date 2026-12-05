"""Resume warm-start PPO following a malformed conditional mask in the simulated opponent."""
import train_mb_grounded_joint as training
from mb_training_forecast_mask import install

base_init=training.ppo.init

def init():
    base_init()
    install(training.data.RUN)

if __name__=="__main__":
    training.ppo.init=init
    training.main()

