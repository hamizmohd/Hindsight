package io.github.hamizmohd.hindsight;

import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;
import java.util.function.Supplier;

/**
 * Follows one rollout in the background and says which model each unit meets. When in doubt, the
 * current one. {@link #route} never throws and never waits for the network. Many threads can share
 * one router.
 */
public final class Router implements AutoCloseable {
    private static final double AFTER = 600; // seconds of reports after the end, to show that nothing went wrong
    private static final List<Integer> CANNOT_REPORT = List.of(403, 404, 405, 501); // may only read, or older server

    /**
     * Where a request goes.
     *
     * @param counts whether it is part of the comparison and should be reported
     */
    public record Route(Arm arm, boolean counts) {}

    /** Some systems stop the first clock while they sleep, and people can change the second. */
    record Times(double ticks, double wall) {
        static Times now() {
            return new Times(System.nanoTime() / 1e9, System.currentTimeMillis() / 1e3);
        }
    }

    private record Epoch(State state, double share) {
        static final Epoch NOTHING = new Epoch(State.UNKNOWN, 0);
    }

    private record Seen(Epoch epoch, Times at) {
        /** Nothing can change any more. A holdback can still end, and so can its model. */
        boolean isFinal() {
            return epoch.state == State.ROLLED_BACK
                    || epoch.state == State.ABORTED
                    || epoch.state == State.COMPLETED && epoch.share == 1;
        }
    }

    private record Answer(Map<String, Object> view, Epoch told) {}

    private final Connection server;
    private final String url;
    private final String rolloutId;
    private final double refresh;
    private final double maxAge;
    private final String name;
    private final Consumer<String> warn;
    private final Supplier<Times> clock;
    private final String id = DecisionLogger.fresh();
    private final ScheduledExecutorService follower;

    private volatile Seen seen;
    private volatile boolean warned;
    private volatile boolean reports = true;
    private volatile boolean closed;
    private String told; // guarded by looking

    private final Object looking = new Object();
    private final Object counting = new Object();
    // Guarded by counting:
    private Epoch epoch = Epoch.NOTHING;
    private long candidate;
    private long control;
    private long withoutId;

    private Router(Builder given) {
        server = new Connection(given.baseUrl, given.key, given.timeout, 0, Duration.ZERO, given.allowHttp);
        rolloutId = given.rolloutId;
        url = server.rolloutUrl(rolloutId);
        refresh = Check.seconds(given.refresh, "refresh");
        maxAge = Check.seconds(given.maxAge, "maxAge");
        if (refresh <= 0 || maxAge < 2 * refresh) {
            throw new ContractError("refresh must be above 0, and maxAge at least twice as long");
        }
        if (maxAge > 86400) {
            throw new ContractError("maxAge may be at most a day");
        }
        name = given.name;
        if (name != null
                && (Check.text(name, "name").codePointCount(0, name.length()) > 100
                        || name.codePoints().anyMatch(Character::isISOControl))) {
            throw new ContractError("name must have 1 to 100 printable characters");
        }
        warn = given.warn;
        clock = given.clock;
        follower = Executors.newSingleThreadScheduledExecutor(work -> {
            Thread thread = new Thread(work, "hindsight-router");
            thread.setDaemon(true); // following alone must not keep a program running
            return thread;
        });
    }

    public static Builder builder(String baseUrl, String rolloutId) {
        return new Builder(baseUrl, rolloutId);
    }

    public static final class Builder {
        private final String baseUrl;
        private final String rolloutId;
        private String key;
        private String name;
        private boolean allowHttp;
        private Duration refresh = Duration.ofSeconds(10);
        private Duration maxAge = Duration.ofSeconds(60);
        private Duration timeout = Duration.ofSeconds(5);
        private Consumer<String> warn =
                message -> System.getLogger("hindsight").log(System.Logger.Level.WARNING, message);
        private Supplier<Times> clock = Times::now;

        private Builder(String baseUrl, String rolloutId) {
            this.baseUrl = baseUrl;
            this.rolloutId = rolloutId;
        }

        /** An access key. {@code hindsight keys create --role router} makes one. */
        public Builder key(String secret) {
            key = secret;
            return this;
        }

        /** What Hindsight calls this router. */
        public Builder name(String shown) {
            name = shown;
            return this;
        }

        /** Between two looks at the rollout. 10 seconds by default. */
        public Builder refresh(Duration time) {
            refresh = time;
            return this;
        }

        /** After this long, a share that was not confirmed is no longer used. 60 seconds by default. */
        public Builder maxAge(Duration time) {
            maxAge = time;
            return this;
        }

        /** For one request to the server. 5 seconds by default. */
        public Builder timeout(Duration time) {
            timeout = time;
            return this;
        }

        /** Allow a key over plain http to another computer. */
        public Builder allowHttp() {
            allowHttp = true;
            return this;
        }

        /** Receives one sentence per change. By default it goes to the system logger "hindsight". */
        public Builder warn(Consumer<String> listener) {
            warn = listener;
            return this;
        }

        Builder clock(Supplier<Times> source) {
            clock = source;
            return this;
        }

        /** Waits for the first answer, but not for long, then follows the rollout in the background. */
        public Router start() {
            Router router = new Router(this);
            router.look();
            router.follow();
            return router;
        }
    }

    private double age(Seen of) {
        Times now = clock.get();
        return Math.max(now.ticks - of.at.ticks, now.wall - of.at.wall);
    }

    private Seen trusted() {
        Seen last = seen; // a finished rollout keeps its share: the old model may not be ready for everyone
        return last != null && (last.epoch.state != State.RUNNING || age(last) <= maxAge) ? last : null;
    }

    private Epoch current() {
        Seen now = trusted();
        return now == null ? Epoch.NOTHING : now.epoch;
    }

    /** The share of units that meet the new model now. */
    public double share() {
        return current().share;
    }

    /** {@link State#UNKNOWN} without a recent answer. */
    public State state() {
        return current().state;
    }

    /** The model for this unit. Someone without an id, which is null or empty, gets the current one. */
    public Route route(String unitId) {
        Epoch now = Epoch.NOTHING;
        Arm arm = Arm.CONTROL;
        boolean counts = false;
        boolean nameless = false;
        Seen last = trusted();
        if (last != null) {
            now = last.epoch;
            try {
                arm = Assignment.assign(unitId, rolloutId, now.share);
                counts = !last.isFinal();
            } catch (ContractError e) {
                nameless = true;
                if (unitId != null && !unitId.isEmpty() && !warned) {
                    warned = true;
                    say(e.getMessage() + ". Such requests get the current model");
                }
            }
        }
        synchronized (counting) {
            // Late by a moment, just as the share changed? Then it belongs to a count that is over.
            if (now.equals(current())) {
                enter(now);
                if (arm == Arm.CANDIDATE) {
                    candidate++;
                } else {
                    control++;
                }
                if (nameless) {
                    withoutId++;
                }
            }
        }
        return new Route(arm, counts);
    }

    private void say(String message) {
        try {
            warn.accept("Hindsight router: " + message);
        } catch (RuntimeException e) {
            // A listener that fails must not stop the traffic.
        }
    }

    /** Counts belong to one state and share, and start again with the next. */
    private void enter(Epoch now) {
        if (!now.equals(epoch)) {
            epoch = now;
            candidate = 0;
            control = 0;
            withoutId = 0;
        }
    }

    private Map<String, Object> report(boolean leaving) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("router", id);
        synchronized (counting) {
            enter(current());
            body.put("state", epoch.state.word);
            body.put("share", epoch.share);
            body.put("candidate", candidate);
            body.put("control", control);
            body.put("without_id", withoutId);
        }
        body.put("max_age", maxAge);
        body.put("name", name);
        body.put("leaving", leaving);
        return body;
    }

    /** What the server says, and what it was told in the same request. */
    private Answer ask() {
        int refused = 0;
        if (reports) {
            Map<String, Object> body = report(false);
            try {
                Map<String, Object> view = server.request(url + "/routers", Json.write(body));
                Epoch said = new Epoch(
                        body.get("state").equals(State.UNKNOWN.word) ? State.UNKNOWN : State.of(body.get("state")),
                        (Double) body.get("share"));
                return new Answer(view, said);
            } catch (ReportError e) {
                if (e.status() == 0) {
                    throw e; // no answer at all, so asking again would only take longer
                }
                refused = e.status();
            }
        }
        // A report that is refused, for whatever reason, must not keep a stop from arriving.
        Map<String, Object> view = server.request(url, null);
        if (CANNOT_REPORT.contains(refused)) {
            reports = false;
            say("cannot report what it does. Give it a key with the role 'router', and a server of the same "
                    + "version. It follows the rollout all the same");
        }
        return new Answer(view, null);
    }

    /** The share and the state, or an error. A strange answer is no answer. */
    private Epoch understand(Map<String, Object> view) {
        if (!rolloutId.equals(view.get("id"))) {
            throw new ReportError("The server described another rollout", 0);
        }
        State state = State.of(view.get("state"));
        if (state == State.ROLLED_BACK || state == State.ABORTED) {
            return new Epoch(state, 0);
        }
        double share = view.get("traffic_share") instanceof Number n ? n.doubleValue() : -1;
        if (!(share >= 0 && share <= 1)) {
            throw new ReportError("The server gave no usable traffic share", 0);
        }
        if (state == State.RUNNING || state == State.COMPLETED && share >= 0.5) { // half is the largest holdback
            return new Epoch(state, share + 0.0); // which turns -0.0 into 0.0
        }
        throw new ReportError("The server's rollout description is not understood", 0);
    }

    /** Asks the server now. Happens by itself every {@code refresh}. Never throws. */
    public void look() {
        synchronized (looking) {
            if (closed) {
                return; // it waited for the goodbye, which must stay the last word
            }
            String problem = "";
            for (int i = 0; i < 2; i++) { // once more after a change, so that the server hears it was followed
                Epoch said;
                try {
                    Times at = clock.get(); // a slow answer is as old as its question
                    Answer answer = ask();
                    Epoch heard = understand(answer.view);
                    if (seen == null || !seen.isFinal()) { // a stop stays a stop
                        seen = new Seen(heard, at);
                    }
                    said = answer.told;
                } catch (ReportError e) {
                    problem = " (" + e.getMessage() + ")";
                    break;
                } catch (RuntimeException e) { // this thread must outlive anything, or nobody follows
                    problem = " (" + e.getClass().getSimpleName() + ")";
                    break;
                }
                if (said == null || said.equals(current())) {
                    break;
                }
            }
            Epoch now = current();
            String text = now.state.word + ", " + Math.round(now.share * 10000) / 100.0 + "% new model";
            if (!text.equals(told)) {
                told = text;
                say(now.state == State.UNKNOWN ? "no recent answer" + problem + ". All get the old model" : text);
            }
        }
    }

    private void follow() {
        long pause = Math.max(1, (long) (refresh * 1000));
        follower.scheduleWithFixedDelay(
                () -> {
                    Seen last = seen;
                    if (closed || last != null && last.isFinal() && (!reports || age(last) > AFTER)) {
                        follower.shutdown();
                    } else {
                        look();
                    }
                },
                pause,
                pause,
                TimeUnit.MILLISECONDS);
    }

    /** Stop following and say goodbye. After {@code maxAge} everyone gets the current model. */
    @Override
    public void close() {
        synchronized (looking) { // waits for a look that is on its way
            if (closed) {
                return;
            }
            closed = true;
            follower.shutdown();
            if (reports) {
                try {
                    server.request(url + "/routers", Json.write(report(true)));
                } catch (ReportError e) {
                    // The server will call it silent instead.
                }
            }
        }
    }
}
