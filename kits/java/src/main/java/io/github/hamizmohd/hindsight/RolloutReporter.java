package io.github.hamizmohd.hindsight;

import java.time.Duration;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.DoubleSupplier;

/**
 * Adds up what each unit did in each arm and posts it to a running rollout. Each unit is sent once,
 * {@code window} after it was first seen. Keep a single reporter per rollout; many threads can share
 * it, and {@link #flush} does not hold them up. State is in memory. It goes on after a rollout that
 * keeps a holdback. Then each unit counts once per period.
 */
public final class RolloutReporter {
    private static final double LARGEST = 1e50; // its square must still be a finite number

    /**
     * What a flush did.
     *
     * @param decision hold, advance, rollback or complete; or null, if nothing was decided
     * @param pending units still inside their window
     * @param discarded units dropped: the stage or state changed, or the server refused their sums
     */
    public record Flushed(
            State state,
            long stage,
            double trafficShare,
            String decision,
            int sentCandidate,
            int sentControl,
            int pending,
            int discarded) {}

    private static final class Unit {
        final Arm arm;
        final double since;
        final Map<String, Double> totals = new HashMap<>();
        long decisions = 1;
        long reported;
        boolean switched;
        boolean incomplete;

        Unit(Arm arm, double since) {
            this.arm = arm;
            this.since = since;
        }
    }

    /** Kept as text, so that a retry can never count twice. */
    private record Batch(int candidate, int control, String body) {}

    private final Connection server;
    private final String url;
    private final Set<String> metrics;
    private final double window;
    private final DoubleSupplier clock;

    private final Object flushing = new Object();
    private Long stage; // guarded by flushing, like the next two
    private Object period;
    private Batch outbox;

    // Guarded by this:
    private final Map<String, Unit> pending = new LinkedHashMap<>();
    private final Set<String> sent = new HashSet<>();
    private int discarded;
    private long ignored;

    private RolloutReporter(Builder given) {
        given.metrics.forEach(m -> Check.text(m, "A metric name"));
        metrics = Set.copyOf(new HashSet<>(given.metrics));
        if (metrics.isEmpty() || metrics.size() != given.metrics.size()) {
            throw new ContractError("metrics must list the rollout's metric names, each once");
        }
        if (given.window == null) {
            throw new ContractError("Set window: how long after a unit is first seen its totals are sent");
        }
        window = Check.seconds(given.window, "window");
        server = new Connection(
                given.baseUrl, given.key, given.timeout, given.retries, given.backoff, given.allowHttp);
        url = server.rolloutUrl(given.rolloutId);
        clock = given.clock;
    }

    /** {@code metrics} are the names that the rollout measures. */
    public static Builder builder(String baseUrl, String rolloutId, Collection<String> metrics) {
        return new Builder(baseUrl, rolloutId, metrics);
    }

    public static final class Builder {
        private final String baseUrl;
        private final String rolloutId;
        private final Collection<String> metrics;
        private Duration window;
        private String key;
        private boolean allowHttp;
        private Duration timeout = Duration.ofSeconds(10);
        private int retries = 3;
        private Duration backoff = Duration.ofMillis(500);
        private DoubleSupplier clock = () -> System.nanoTime() / 1e9;

        private Builder(String baseUrl, String rolloutId, Collection<String> metrics) {
            this.baseUrl = baseUrl;
            this.rolloutId = rolloutId;
            this.metrics = metrics;
        }

        /** How long after a unit is first seen its totals are sent. It has no default. */
        public Builder window(Duration time) {
            window = time;
            return this;
        }

        /** An access key. {@code hindsight keys create --role submitter} makes one. */
        public Builder key(String secret) {
            key = secret;
            return this;
        }

        /** For one request to the server. 10 seconds by default. */
        public Builder timeout(Duration time) {
            timeout = time;
            return this;
        }

        /** How often a request is repeated, with a pause that doubles. 3 times, from half a second. */
        public Builder retries(int times, Duration pause) {
            retries = times;
            backoff = pause;
            return this;
        }

        /** Allow a key over plain http to another computer. */
        public Builder allowHttp() {
            allowHttp = true;
            return this;
        }

        Builder clock(DoubleSupplier source) {
            clock = source;
            return this;
        }

        public RolloutReporter build() {
            return new RolloutReporter(this);
        }
    }

    /** Records for units already sent, discarded or never exposed. */
    public synchronized long ignored() {
        return ignored;
    }

    /** Call before every routed decision, including repeated users. */
    public synchronized void expose(String unitId, Arm arm) {
        Check.text(unitId, "unitId");
        Objects.requireNonNull(arm, "arm");
        Unit unit = pending.get(unitId);
        if (sent.contains(unitId)) {
            ignored++;
        } else if (unit == null) {
            pending.put(unitId, new Unit(arm, clock.getAsDouble()));
        } else {
            unit.decisions++;
            if (unit.arm != arm) {
                unit.switched = true;
                ignored++;
            }
        }
    }

    /** Add every metric once for one exposed decision, including known zeros. */
    public synchronized void add(String unitId, Map<String, ?> outcomes) {
        if (!metrics.containsAll(outcomes.keySet())) {
            throw new ContractError("Unknown metrics in " + outcomes.keySet() + ". The rollout has " + metrics);
        }
        Unit unit = pending.get(unitId);
        Map<String, Double> sums = new HashMap<>();
        outcomes.forEach((name, value) -> {
            double before = unit == null ? 0 : unit.totals.getOrDefault(name, 0.0);
            sums.put(name, before + Check.number(value, "Outcome '" + name + "'").doubleValue());
        });
        if (unit == null) {
            ignored++;
            return;
        }
        if (sums.values().stream().anyMatch(v -> Math.abs(v) > LARGEST)) {
            throw new ContractError("A unit's total may be at most " + LARGEST);
        }
        unit.totals.putAll(sums);
        if (sums.size() != metrics.size() || unit.reported >= unit.decisions) {
            unit.incomplete = true;
        } else {
            unit.reported++;
        }
    }

    private synchronized void discard() {
        discarded += pending.size();
        sent.addAll(pending.keySet());
        pending.clear();
        if (outbox != null) {
            discarded += outbox.candidate + outbox.control;
            outbox = null;
        }
    }

    /** After the rollout, a new period counts every unit afresh. */
    private synchronized void renew(Map<String, Object> view) {
        Object now = view.get("period");
        if (Boolean.TRUE.equals(view.get("watching")) && now != null && !now.equals(period)) {
            sent.clear();
            period = now;
        }
    }

    /** Adds without losing small numbers next to large ones. */
    private static double sum(double[] values) {
        double total = 0;
        double lost = 0;
        for (double v : values) {
            double next = total + v;
            lost += Math.abs(total) >= Math.abs(v) ? total - next + v : v - next + total;
            total = next;
        }
        return total + lost;
    }

    private Batch take(List<String> order, long now, boolean decisionCounts) {
        Map<Arm, List<Unit>> ready = Map.of(Arm.CANDIDATE, new ArrayList<>(), Arm.CONTROL, new ArrayList<>());
        synchronized (this) {
            double cutoff = clock.getAsDouble() - window;
            for (Iterator<Map.Entry<String, Unit>> all = pending.entrySet().iterator(); all.hasNext(); ) {
                Map.Entry<String, Unit> one = all.next();
                Unit unit = one.getValue();
                if (decisionCounts || !unit.switched) {
                    if (unit.since > cutoff) {
                        continue;
                    }
                    ready.get(unit.arm).add(unit);
                }
                sent.add(one.getKey());
                all.remove();
            }
        }
        int fresh = ready.get(Arm.CANDIDATE).size();
        int old = ready.get(Arm.CONTROL).size();
        if (fresh + old == 0) {
            return null;
        }
        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("key", DecisionLogger.fresh());
        payload.put("stage", now);
        for (Arm arm : Arm.values()) {
            List<Unit> units = ready.get(arm);
            List<Double> totals = new ArrayList<>();
            List<Double> squares = new ArrayList<>();
            List<Double> products = new ArrayList<>();
            for (String metric : order) {
                double[] values = ready.get(arm).stream()
                        .mapToDouble(u -> u.totals.getOrDefault(metric, 0.0))
                        .toArray();
                totals.add(sum(values));
                if (decisionCounts) {
                    products.add(sum(units.stream().mapToDouble(
                            u -> u.decisions * u.totals.getOrDefault(metric, 0.0)).toArray()));
                }
                for (int i = 0; i < values.length; i++) {
                    values[i] *= values[i];
                }
                squares.add(sum(values));
            }
            Map<String, Object> part = new LinkedHashMap<>();
            part.put("count", units.size());
            part.put("total", totals);
            part.put("total_squares", squares);
            if (decisionCounts) {
                part.put("assigned", units.size());
                part.put("decisions", units.stream().mapToLong(u -> u.decisions).sum());
                part.put("decision_squares", units.stream().mapToLong(u -> u.decisions * u.decisions).sum());
                part.put("decision_products", products);
                part.put("reported", units.stream().filter(u -> !u.switched && !u.incomplete)
                        .mapToLong(u -> u.reported).sum());
            }
            payload.put(arm.word, part);
        }
        return new Batch(fresh, old, Json.write(payload));
    }

    /** The stage that wants results now, or null. Servers before 2.2 do not say. */
    private static Long reportStage(Map<String, Object> view) {
        Object stage = view.containsKey("report_stage")
                ? view.get("report_stage")
                : State.RUNNING.word.equals(view.get("state")) ? view.get("stage") : null;
        return stage instanceof Long number ? number : null;
    }

    private static List<String> order(Map<String, Object> view) {
        List<String> names = new ArrayList<>();
        if (view.get("metrics") instanceof List<?> all
                && State.of(view.get("state")) != null
                && view.get("stage") instanceof Long
                && view.get("traffic_share") instanceof Number) {
            for (Object one : all) {
                if (one instanceof Map<?, ?> metric && metric.get("name") instanceof String name) {
                    names.add(name);
                }
            }
            if (names.size() == all.size()) {
                return names;
            }
        }
        throw new ReportError("The server's rollout description is not understood", 0);
    }

    /**
     * Send units whose window has closed. Safe to call again after any failure. Call it once at
     * start too.
     *
     * @throws ReportError if the server cannot be reached or refuses. Call it again. Only sums
     *     that the server refused as wrong are lost, and count as discarded.
     */
    public Flushed flush() {
        synchronized (flushing) {
            Map<String, Object> view = server.request(url, null);
            List<String> order = order(view);
            if (order.size() != metrics.size() || !metrics.containsAll(order)) {
                throw new ContractError("The rollout measures " + order + ", not " + metrics);
            }
            Long wanted = reportStage(view);
            Long now = wanted == null ? (Long) view.get("stage") : wanted;
            if (wanted == null || stage != null && !stage.equals(now)) {
                discard();
            }
            stage = now;
            renew(view);
            int candidate = 0;
            int control = 0;
            boolean fresh = false;
            while (now.equals(reportStage(view))) {
                if (outbox == null) {
                    if (fresh) {
                        break;
                    }
                    fresh = true;
                    outbox = take(order, now, Boolean.TRUE.equals(view.get("decision_counts")));
                    if (outbox == null) {
                        break;
                    }
                }
                Map<String, Object> answer;
                try {
                    answer = server.request(url + "/observations", outbox.body);
                } catch (ReportError e) {
                    if (e.status() == 409) { // the rollout closed or moved on; the next flush reports it
                        discard();
                    } else if (List.of(400, 413, 422).contains(e.status())) {
                        // Never accepted, and it must not block what comes after it.
                        synchronized (this) {
                            discarded += outbox.candidate + outbox.control;
                        }
                        outbox = null;
                    }
                    throw e;
                }
                view = new HashMap<>(view);
                view.putAll(answer);
                candidate += outbox.candidate;
                control += outbox.control;
                outbox = null;
                renew(view);
            }
            Object decided = view.get("decision") instanceof Map<?, ?> decision ? decision.get("action") : null;
            synchronized (this) {
                int dropped = discarded;
                discarded = 0;
                return new Flushed(
                        State.of(view.get("state")),
                        now,
                        ((Number) view.get("traffic_share")).doubleValue(),
                        (String) decided,
                        candidate,
                        control,
                        pending.size(),
                        dropped);
            }
        }
    }
}
