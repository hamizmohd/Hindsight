package io.github.hamizmohd.hindsight;

import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.DoubleSupplier;

/**
 * Chooses an action at random and reports the exact probability it was drawn with. Many threads can
 * share one.
 */
public final class Explorer {
    /**
     * An action and how likely it was.
     *
     * @param propensity log exactly this number
     */
    public record Choice(String action, double propensity, Map<String, Double> probabilities) {}

    private final List<String> actions;
    private final boolean softmax;
    private final double epsilon;
    private final double temperature;
    private final double floor;
    private final DoubleSupplier random;

    private Explorer(Builder given) {
        actions = given.actions;
        int count = actions.size();
        softmax = given.softmax;
        epsilon = given.epsilon;
        temperature = given.temperature;
        floor = given.floor == null ? Math.min(0.01, 0.5 / count) : given.floor;
        random = given.random;
        if (!(floor > 0 && floor <= 1.0 / count)) {
            throw new ContractError(
                    "floor must be above 0 and at most 1/" + count + ", or some actions could never happen");
        }
    }

    /** Mostly the best action, unless the builder is told otherwise. */
    public static Builder builder(Collection<String> actions) {
        return new Builder(actions);
    }

    public static final class Builder {
        private final List<String> actions;
        private boolean softmax;
        private double epsilon = 0.1;
        private double temperature = 1;
        private Double floor;
        private DoubleSupplier random = () -> ThreadLocalRandom.current().nextDouble();

        private Builder(Collection<String> given) {
            if (given.size() < 2 || given.size() > 1000) {
                throw new ContractError("Give 2 to 1000 actions, not " + given.size());
            }
            given.forEach(a -> Check.text(a, "An action name"));
            actions = List.copyOf(given);
            if (new HashSet<>(actions).size() != actions.size()) {
                throw new ContractError("Action names must be unique");
            }
        }

        /** The best action, except in this share of all decisions, when any action can come. 0.1 by default. */
        public Builder epsilon(double share) {
            if (!(share >= 0 && share <= 1)) {
                throw new ContractError("epsilon must be between 0 and 1");
            }
            epsilon = share;
            softmax = false;
            return this;
        }

        /** Better actions more often, by their score. The higher the temperature, the more even. */
        public Builder softmax(double heat) {
            if (!(heat > 0 && Double.isFinite(heat))) {
                throw new ContractError("temperature must be above 0");
            }
            temperature = heat;
            softmax = true;
            return this;
        }

        /** The lowest probability that any allowed action can have. */
        public Builder floor(double lowest) {
            floor = lowest;
            return this;
        }

        /** Gives numbers from 0 up to but not including 1. For tests. */
        public Builder random(DoubleSupplier source) {
            random = source;
            return this;
        }

        public Explorer build() {
            return new Explorer(this);
        }
    }

    private double[] inOrder(Map<String, ? extends Number> scores) {
        if (scores.size() != actions.size() || !scores.keySet().containsAll(actions)) {
            throw new ContractError("scores must have exactly one entry per action");
        }
        return actions.stream()
                .mapToDouble(a -> Check.number(scores.get(a), "A score").doubleValue())
                .toArray();
    }

    private double[] distribution(double[] scores, Collection<String> allowed) {
        if (scores.length != actions.size()) {
            throw new ContractError("scores must have exactly one entry per action");
        }
        Set<String> may = allowed == null ? null : new HashSet<>(allowed);
        if (may != null && !actions.containsAll(may)) {
            may.removeAll(actions);
            throw new ContractError("Unknown allowed actions: " + may.stream().limit(5).toList());
        }
        int kept = 0;
        double top = Double.NEGATIVE_INFINITY;
        boolean[] open = new boolean[scores.length];
        for (int i = 0; i < scores.length; i++) {
            Check.finite(scores[i], "A score");
            open[i] = may == null || may.contains(actions.get(i));
            if (open[i]) {
                kept++;
                top = Math.max(top, scores[i]);
            }
        }
        if (kept == 0) {
            throw new ContractError("No action is allowed");
        }
        double whole = 0;
        double[] out = new double[scores.length];
        for (int i = 0; i < out.length; i++) {
            if (open[i]) {
                out[i] = softmax ? Math.exp((scores[i] - top) / temperature) : scores[i] == top ? 1 : 0;
                whole += out[i];
            }
        }
        double explore = softmax ? 0 : epsilon;
        double total = 0;
        for (int i = 0; i < out.length; i++) {
            if (open[i]) {
                double base = explore / kept + (1 - explore) * out[i] / whole;
                out[i] = floor + Math.max(0, 1 - kept * floor) * base;
                total += out[i];
            }
        }
        for (int i = 0; i < out.length; i++) {
            out[i] /= total; // removes rounding only; the draw uses these same numbers
        }
        return out;
    }

    private Map<String, Double> named(double[] values) {
        Map<String, Double> out = new LinkedHashMap<>();
        for (int i = 0; i < values.length; i++) {
            out.put(actions.get(i), values[i]);
        }
        return Collections.unmodifiableMap(out);
    }

    private Choice draw(double[] p) {
        double drawn = random.getAsDouble() * Arrays.stream(p).reduce(0, Double::sum);
        double reached = 0;
        int index = -1;
        for (int i = 0; i < p.length; i++) {
            if (p[i] == 0) {
                continue;
            }
            index = i; // stays at the last possible action if rounding leaves a gap at the top
            reached += p[i];
            if (drawn < reached) {
                break;
            }
        }
        return new Choice(actions.get(index), p[index], named(p));
    }

    /** How likely each action is. {@code allowed} may be null, for all. */
    public Map<String, Double> probabilities(Map<String, ? extends Number> scores, Collection<String> allowed) {
        return named(distribution(inOrder(scores), allowed));
    }

    /** One score per action, in the order of the actions. */
    public Map<String, Double> probabilities(double[] scores, Collection<String> allowed) {
        return named(distribution(scores, allowed));
    }

    public Choice choose(Map<String, ? extends Number> scores) {
        return choose(scores, null);
    }

    /**
     * Apply business rules through {@code allowed}. Changing the action afterwards makes the logged
     * number false.
     */
    public Choice choose(Map<String, ? extends Number> scores, Collection<String> allowed) {
        return draw(distribution(inOrder(scores), allowed));
    }

    /** One score per action, in the order of the actions. */
    public Choice choose(double[] scores, Collection<String> allowed) {
        return draw(distribution(scores, allowed));
    }
}
