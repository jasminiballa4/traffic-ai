from src.simulate_day import run_simulation
from src.ai_decision import make_decision

def main():
    print("Starting Traffic AI System...\n")

    # Run simulation
    simulation_result = run_simulation()

    print("Simulation Result:")
    print(simulation_result)

    # AI decision
    decision = make_decision(simulation_result)

    print("\nAI Decision:")
    print(decision)


if __name__ == "__main__":
    main()