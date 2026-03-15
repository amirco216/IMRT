import config
import solver
import add_to_table


def main():
    print("Start main")

    # Iterate based on configurations
    for run in range(0, config.RUNS):
        for n in config.N_VALUES:
            # Create a unique but deterministic seed for this specific run
            current_seed = config.BASE_SEED + run

            # Pass the seed to the solver
            run_times, max_sub_run, overhead = solver.all_run(n, config.SUB_RUNS, current_seed)

            # Save results
            add_to_table.save_overhead(n, overhead, config.OVERHEAD_FILE)
            add_to_table.save_block(n, run_times, config.RUNTIME_FILE)
            add_to_table.save_block(n, max_sub_run, config.MAX_SUB_FILE)

    # Consolidate stats
    final_df = add_to_table.create_consolidated_stats(
        config.RUNTIME_FILE,
        config.OVERHEAD_FILE,
        config.MAX_SUB_FILE,
        config.OUTPUT_FILE
    )

    print(f"\nSuccessfully created and saved the consolidated file: {config.OUTPUT_FILE}")
    print("\nPreview of the final DataFrame:")
    print(final_df.head())


if __name__ == "__main__":
    main()