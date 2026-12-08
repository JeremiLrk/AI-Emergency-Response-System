RESULTS="Part 2/results/rl-lab"

# Create the logs directory if necessary.
mkdir -p "$RESULTS/logs"

# Train two independent models with different reward functions.
for reward in critical24 critical36; do

    # Avoid overwriting or duplicating existing experiments.
    if [ -e "$RESULTS/reward-$reward" ]; then
        echo "Skipping existing run: $reward"
        continue
    fi

    # Start training using the custom reward configuration.
    python -B train_dispatch.py train \
        --days "Part 2/Generated/RL-Lab-137" \
        --generator-seed 137 \
        --seed 31 \
        --training-days 32 \
        --rounds 2 \
        --alpha .003 \
        --epsilon-start .50 \
        --epsilon-end .05 \
        --optional-work .03 \
        --optional-initial-q 0 \
        --rewards "$RESULTS/rewards/$reward.json" \
        --output "$RESULTS/reward-$reward" \
        > "$RESULTS/logs/reward-$reward.log" 2>&1 &

    echo "Started $reward with PID $!"
done

wait