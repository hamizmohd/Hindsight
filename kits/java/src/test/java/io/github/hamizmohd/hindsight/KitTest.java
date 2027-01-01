package io.github.hamizmohd.hindsight;

import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;
import java.util.stream.IntStream;

/** Run with the folder kits/cases. Needs nothing but Java, like the kit itself. */
public final class KitTest {
    private static final String KEY = "hsk_1_topsecret";
    private static final List<String> USERS =
            IntStream.range(0, 400).mapToObj(i -> "u" + i).toList();
    private static final Duration NONE = Duration.ZERO;

    private interface Test {
        void run() throws Exception;
    }

    private static Path cases;
    private static int failed;

    private KitTest() {}

    public static void main(String[] args) {
        cases = Path.of(args[0]);
        test("assigns every unit as the Python kit does", KitTest::assigns);
        test("explores with the same probabilities, and draws with them", KitTest::explores);
        test("the router cases", KitTest::routerCases);
        test("the router tells what it did, and no user ids", KitTest::tells);
        test("many threads can share a router, and every request is counted", KitTest::threads);
        test("a request that is late does not wipe the new counts", KitTest::late);
        test("a listener that fails does not stop the router", KitTest::listener);
        test("the router follows by itself, and stops when closed", KitTest::follows);
        test("a look that waited for the goodbye asks nothing", KitTest::goodbye);
        test("refuses unsafe or wrong settings, and never shows the key", KitTest::settings);
        test("gives up on a server that never finishes its answer", KitTest::stalls);
        test("the reporter sends each unit once, also after a lost answer", KitTest::reports);
        test("a closed rollout drops what was not sent", KitTest::conflict);
        test("a refused report does not hold up the next one", KitTest::refused);
        test("many threads can use a reporter while it sends", KitTest::reportsFromThreads);
        test("the logger refuses what could not be used later", KitTest::logs);
        test("the logger goes on after an interrupted thread", KitTest::interrupted);
        test("reads and writes JSON", KitTest::json);
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void test(String name, Test body) {
        try {
            body.run();
            System.out.println("ok   " + name);
        } catch (Exception | AssertionError e) {
            failed++;
            System.out.println("FAIL " + name);
            e.printStackTrace(System.out);
        }
    }

    private static void same(Object expected, Object found, String where) {
        if (!Objects.equals(expected, found)) {
            throw new AssertionError(where + ": expected " + expected + ", found " + found);
        }
    }

    private static void yes(boolean value, String what) {
        same(true, value, what);
    }

    private static <T extends Exception> T fails(Class<T> with, Test body) throws Exception {
        try {
            body.run();
        } catch (Exception e) {
            if (with.isInstance(e)) {
                return with.cast(e);
            }
            throw e;
        }
        throw new AssertionError("no " + with.getSimpleName());
    }

    @SuppressWarnings("unchecked")
    private static <T> T as(Object value) {
        return (T) value;
    }

    private static List<Map<String, Object>> cases(String name) throws IOException {
        return as(Json.read(Files.readString(cases.resolve(name + ".json"))));
    }

    /** One request. {@code body} is null for GET. */
    private record Asked(String method, String key, String text, Map<String, Object> body) {}

    /** {@code answer} returns a status or an object. */
    private static final class Fake implements AutoCloseable {
        final List<Asked> asked = new CopyOnWriteArrayList<>();
        final HttpServer server;
        final String url;

        Fake(Function<Asked, Object> answer) throws IOException {
            server = HttpServer.create(new InetSocketAddress(InetAddress.getByName("127.0.0.1"), 0), 0);
            server.setExecutor(Executors.newCachedThreadPool(work -> {
                Thread thread = new Thread(work);
                thread.setDaemon(true);
                return thread;
            }));
            server.createContext("/", exchange -> {
                String text = new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
                Asked one = new Asked(
                        exchange.getRequestMethod(),
                        exchange.getRequestHeaders().getFirst("Authorization"),
                        text,
                        text.isEmpty() ? null : Json.readObject(text));
                asked.add(one);
                Object said = answer.apply(one);
                int status = said instanceof Integer code ? code : 200;
                Object body = said instanceof Integer ? Map.of("detail", "no, " + KEY + ", " + said) : said;
                byte[] bytes = Json.write(body).getBytes(StandardCharsets.UTF_8);
                exchange.getResponseHeaders().add("Location", "http://127.0.0.1:1/");
                exchange.sendResponseHeaders(status, bytes.length);
                exchange.getResponseBody().write(bytes);
                exchange.close();
            });
            server.start();
            url = "http://127.0.0.1:" + server.getAddress().getPort();
        }

        List<Asked> posts(int from) {
            return asked.subList(from, asked.size()).stream()
                    .filter(a -> a.method.equals("POST"))
                    .toList();
        }

        @Override
        public void close() {
            server.stop(0);
        }
    }

    private static Map<String, Object> running(double share) {
        return Map.of("id", "r1", "state", "running", "traffic_share", share);
    }

    private static void assigns() throws Exception {
        for (Map<String, Object> one : cases("assign")) {
            String unit = as(one.get("unit"));
            String salt = as(one.get("salt"));
            double position = (Double) one.get("position");
            same(Arm.CONTROL, Assignment.assign(unit, salt, position), unit);
            same(Arm.CANDIDATE, Assignment.assign(unit, salt, position + 0x1p-53), unit); // positions are multiples
        }
        same(Arm.CONTROL, Assignment.assign("u", "s", 0), "0");
        same(Arm.CANDIDATE, Assignment.assign("u", "s", 1), "1");
        for (String wrong : new String[] {"", null, "\ud800", "\udc00x", "x\ud800"}) {
            fails(ContractError.class, () -> Assignment.assign(wrong, "s", 1));
        }
        for (double wrong : new double[] {1.1, -0.1, Double.NaN}) {
            fails(ContractError.class, () -> Assignment.assign("u", "s", wrong));
        }
        fails(ContractError.class, () -> Assignment.assign("u", "", 1));
    }

    private static void explores() throws Exception {
        for (Map<String, Object> one : cases("explorer")) {
            List<String> actions = as(one.get("actions"));
            List<Number> scores = as(one.get("scores"));
            Map<String, Number> options = as(one.get("options"));
            Map<String, Number> expected = as(one.get("probabilities"));
            Explorer.Builder made = Explorer.builder(actions);
            if ("softmax".equals(((Map<?, ?>) options).get("strategy"))) {
                made.softmax(options.get("temperature").doubleValue());
            } else if (options.containsKey("epsilon")) {
                made.epsilon(options.get("epsilon").doubleValue());
            }
            if (options.containsKey("floor")) {
                made.floor(options.get("floor").doubleValue());
            }
            double[] values = scores.stream().mapToDouble(Number::doubleValue).toArray();
            Map<String, Number> named = new HashMap<>();
            for (int i = 0; i < values.length; i++) {
                named.put(actions.get(i), scores.get(i));
            }
            Map<String, Double> found = made.build().probabilities(values, as(one.get("allowed")));
            same(found, made.build().probabilities(named, as(one.get("allowed"))), "by name");
            for (String a : actions) {
                yes(Math.abs(found.get(a) - expected.get(a).doubleValue()) < 1e-15, a + " " + found.get(a));
            }
        }
        for (double[] draw : new double[][] {{0, 0}, {0.95, 2}, {1 - 0x1p-53, 2}}) {
            Explorer.Choice choice = Explorer.builder(List.of("0", "1", "2"))
                    .epsilon(0)
                    .floor(0.1)
                    .random(() -> draw[0])
                    .build()
                    .choose(new double[] {1, 0, 0}, List.of("0", "2"));
            same((int) draw[1], Integer.parseInt(choice.action()), "drawn");
            same(choice.probabilities().get(choice.action()), choice.propensity(), "propensity");
        }
        Explorer top = Explorer.builder(List.of("a", "b", "c")).random(() -> 1).build();
        same("b", top.choose(new double[] {0, 0, 0}, List.of("a", "b")).action(), "never one that is not allowed");
        fails(ContractError.class, () -> Explorer.builder(List.of("a")));
        fails(ContractError.class, () -> Explorer.builder(List.of("a", "a")));
        fails(ContractError.class, () -> Explorer.builder(List.of("a", "")));
        fails(ContractError.class, () -> Explorer.builder(List.of("a", "b")).epsilon(2));
        fails(ContractError.class, () -> Explorer.builder(List.of("a", "b")).softmax(0));
        fails(ContractError.class, () -> Explorer.builder(List.of("a", "b")).floor(0.6).build());
        Explorer explorer = Explorer.builder(List.of("a", "b")).build();
        fails(ContractError.class, () -> explorer.choose(new double[] {1}, null));
        fails(ContractError.class, () -> explorer.choose(new double[] {1, Double.NaN}, null));
        fails(ContractError.class, () -> explorer.choose(Map.of("a", 1)));
        fails(ContractError.class, () -> explorer.choose(Map.of("a", 1, "c", 2)));
        fails(ContractError.class, () -> explorer.choose(Map.of("a", 1, "b", 2), List.of("z")));
        fails(ContractError.class, () -> explorer.choose(Map.of("a", 1, "b", 2), List.of()));
    }

    private static void routerCases() throws Exception {
        for (Map<String, Object> one : cases("router")) {
            List<Map<String, Object>> steps = as(one.get("steps"));
            Object[] step = {steps.get(0)};
            double[] now = {1000};
            try (Fake fake = new Fake(asked -> {
                        Map<String, Object> current = as(step[0]);
                        Object said = asked.method.equals("POST") && current.get("refuse") != null
                                ? current.get("refuse")
                                : current.get("answer");
                        if (said instanceof Long status) {
                            return status.intValue();
                        }
                        Map<String, Object> view = new HashMap<>(Map.of("id", "r1"));
                        view.putAll(as(said));
                        return view;
                    });
                    Router router = Router.builder(fake.url, "r1")
                            .refresh(Duration.ofSeconds(30))
                            .maxAge(Duration.ofSeconds(60))
                            .warn(m -> {})
                            .clock(() -> new Router.Times(now[0], now[0]))
                            .start()) {
                for (int i = 0; i < steps.size(); i++) {
                    Map<String, Object> next = steps.get(i);
                    String where = one.get("name") + ", step " + i;
                    step[0] = next;
                    now[0] += next.get("wait") instanceof Number n ? n.doubleValue() : 0;
                    int before = i == 0 ? 0 : fake.asked.size();
                    if (i > 0) {
                        router.look();
                    }
                    double share = ((Number) next.get("share")).doubleValue();
                    same(next.get("state"), router.state().word, where);
                    same(share, router.share(), where);
                    for (String user : USERS) {
                        same(
                                new Router.Route(
                                        Assignment.assign(user, "r1", share), (Boolean) next.get("counts")),
                                router.route(user),
                                where);
                    }
                    if (next.get("reports") != null) {
                        same(
                                next.get("reports"),
                                fake.posts(before).stream().map(a -> a.body.get("state")).toList(),
                                where);
                    }
                }
            }
        }
    }

    private static void tells() throws Exception {
        try (Fake fake = new Fake(asked -> running(0.5))) {
            List<String> said = new CopyOnWriteArrayList<>();
            Router router = Router.builder(fake.url, "r1").key(KEY).name("shop").warn(said::add).start();
            long fresh = USERS.stream().filter(u -> router.route(u).arm() == Arm.CANDIDATE).count();
            for (String nobody : new String[] {null, "", "\ud800"}) {
                same(new Router.Route(Arm.CONTROL, false), router.route(nobody), "nobody");
            }
            router.close();
            router.close();
            Asked last = fake.asked.get(fake.asked.size() - 1);
            same(
                    List.of(fresh, 403 - fresh, 3L, true, "shop", 60L),
                    List.of(
                            last.body.get("candidate"),
                            last.body.get("control"),
                            last.body.get("without_id"),
                            last.body.get("leaving"),
                            last.body.get("name"),
                            last.body.get("max_age")),
                    "the last report");
            same("Bearer " + KEY, last.key, "key");
            same(
                    List.of(false, false, true),
                    fake.asked.stream().map(a -> a.body.get("leaving")).toList(),
                    "reports");
            yes(fake.asked.stream().noneMatch(a -> a.text.contains("u399")), "no user ids");
            same(2, said.size(), "warnings " + said);
        }
    }

    private static void together(int threads, Test work) throws Exception {
        CountDownLatch done = new CountDownLatch(threads);
        List<Throwable> problems = new CopyOnWriteArrayList<>();
        for (int i = 0; i < threads; i++) {
            new Thread(() -> {
                        try {
                            work.run();
                        } catch (Exception | AssertionError e) {
                            problems.add(e);
                        }
                        done.countDown();
                    })
                    .start();
        }
        done.await();
        same(List.of(), problems, "problems in threads");
    }

    private static void threads() throws Exception {
        double[] share = {0.5};
        try (Fake fake = new Fake(asked -> running(share[0]))) {
            Router router = Router.builder(fake.url, "r1").warn(m -> {}).start();
            together(8, () -> {
                for (int i = 0; i < 20_000; i++) {
                    Router.Route route = router.route(USERS.get(i % 400));
                    same(Assignment.assign(USERS.get(i % 400), "r1", 0.5), route.arm(), "arm");
                    if (i % 5000 == 0) {
                        router.look();
                    }
                }
            });
            share[0] = 1;
            router.look();
            router.route("u1");
            router.close();
            List<Asked> all = fake.asked;
            Asked before = all.stream()
                    .filter(a -> ((Number) a.body.get("share")).doubleValue() == 0.5)
                    .reduce((a, b) -> b)
                    .orElseThrow();
            same(160_000L, (Long) before.body.get("candidate") + (Long) before.body.get("control"), "counted");
            Asked last = all.get(all.size() - 1);
            same(List.of(1L, 0L), List.of(last.body.get("candidate"), last.body.get("control")), "counts anew");
        }
    }

    private static void late() throws Exception {
        double[] share = {0.5};
        Router[] router = {null};
        boolean[] change = {false};
        try (Fake fake = new Fake(asked -> running(share[0]))) {
            router[0] = Router.builder(fake.url, "r1")
                    .warn(m -> {})
                    .clock(() -> {
                        if (change[0]) { // the share changes while a request is on its way
                            change[0] = false;
                            share[0] = 1;
                            router[0].look();
                            USERS.subList(0, 3).forEach(router[0]::route);
                        }
                        return new Router.Times(0, 0);
                    })
                    .start();
            change[0] = true;
            router[0].route("late");
            router[0].close();
            Asked last = fake.asked.get(fake.asked.size() - 1);
            same(List.of(3L, 0L), List.of(last.body.get("candidate"), last.body.get("control")), "the new counts");
        }
    }

    private static void listener() throws Exception {
        try (Fake fake = new Fake(asked -> running(1));
                Router router = Router.builder(fake.url, "r1")
                        .warn(m -> {
                            throw new IllegalStateException();
                        })
                        .start()) {
            same(Arm.CANDIDATE, router.route("u").arm(), "arm");
            same(new Router.Route(Arm.CONTROL, false), router.route("\ud800"), "not Unicode");
        }
    }

    private static void follows() throws Exception {
        String[] state = {"running"};
        try (Fake fake = new Fake(asked -> Map.of("id", "r1", "state", state[0], "traffic_share", 1))) {
            Router router = Router.builder(fake.url, "r1")
                    .refresh(Duration.ofMillis(20))
                    .warn(m -> {})
                    .start();
            same(State.RUNNING, router.state(), "at first");
            state[0] = "rolled_back";
            for (int i = 0; i < 500 && router.state() != State.ROLLED_BACK; i++) {
                Thread.sleep(10);
            }
            same(new Router.Route(Arm.CONTROL, false), router.route("u1"), "after the stop");
            router.close();
            int asked = fake.asked.size();
            Thread.sleep(150);
            same(asked, fake.asked.size(), "requests after closing");
        }
    }

    private static void goodbye() throws Exception {
        CountDownLatch reached = new CountDownLatch(1);
        CountDownLatch goOn = new CountDownLatch(1);
        try (Fake fake = new Fake(asked -> Map.of("id", "r1", "state", "rolled_back", "traffic_share", 0))) {
            Router router = Router.builder(fake.url, "r1")
                    .refresh(Duration.ofMillis(20))
                    .warn(m -> {})
                    .clock(() -> {
                        // After a stop, the follower reads the clock once just before it looks. Hold it there.
                        Thread now = Thread.currentThread();
                        if (now.getName().equals("hindsight-router")
                                && Arrays.stream(now.getStackTrace()).noneMatch(f -> f.getMethodName().equals("look"))) {
                            reached.countDown();
                            try {
                                goOn.await();
                            } catch (InterruptedException e) {
                                now.interrupt();
                            }
                        }
                        return new Router.Times(0, 0);
                    })
                    .start();
            yes(reached.await(10, TimeUnit.SECONDS), "the follower is about to look");
            router.close();
            int asked = fake.asked.size();
            goOn.countDown();
            Thread.sleep(150);
            same(asked, fake.asked.size(), "requests after the goodbye");
        }
    }

    private static void settings() throws Exception {
        fails(ContractError.class, () -> Router.builder("ftp://x", "r1").start());
        fails(ContractError.class, () -> Router.builder(null, "r1").start());
        fails(ContractError.class, () -> Router.builder("https://me:pw@x", "r1").start());
        fails(ContractError.class, () -> Router.builder("http://example.com", "r1").key("abcd").start());
        fails(ContractError.class, () -> Router.builder("https://x", "r1").key("a b").start());
        fails(ContractError.class, () -> Router.builder("https://x", "").start());
        Duration forty = Duration.ofSeconds(40);
        fails(ContractError.class, () -> Router.builder("https://x", "r1").refresh(forty).start());
        fails(ContractError.class, () -> Router.builder("https://x", "r1").maxAge(Duration.ofDays(2)).start());
        fails(ContractError.class, () -> Router.builder("https://x", "r1").name("\n").start());
        fails(ContractError.class, () -> Router.builder("https://x", "r1").timeout(NONE).start());
        RolloutReporter.Builder noWindow = RolloutReporter.builder("https://x", "r1", List.of("m"));
        fails(ContractError.class, noWindow::build);
        fails(ContractError.class, () -> RolloutReporter.builder("https://x", "r1", List.of("m", "m")).window(NONE).build());
        try (Fake fake = new Fake(asked -> 302)) {
            RolloutReporter reporter = RolloutReporter.builder(fake.url, "r1", List.of("m"))
                    .window(NONE)
                    .key(KEY)
                    .build();
            ReportError error = fails(ReportError.class, reporter::flush);
            same(302, error.status(), "status");
            yes(!error.getMessage().contains("topsecret") && error.getMessage().contains("***"), error.getMessage());
            same(1, fake.asked.size(), "it did not follow");
        }
    }

    private static void stalls() throws Exception {
        try (java.net.ServerSocket socket = new java.net.ServerSocket(0, 5, InetAddress.getByName("127.0.0.1"))) {
            Thread thread = new Thread(() -> {
                try (java.net.Socket one = socket.accept()) {
                    one.getOutputStream()
                            .write("HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{".getBytes(StandardCharsets.US_ASCII));
                    one.getOutputStream().flush();
                    Thread.sleep(20_000);
                } catch (IOException | InterruptedException e) {
                    // The other side gave up, as it should.
                }
            });
            thread.setDaemon(true);
            thread.start();
            long before = System.nanoTime();
            Router router = Router.builder("http://127.0.0.1:" + socket.getLocalPort(), "r1")
                    .timeout(Duration.ofMillis(300))
                    .warn(m -> {})
                    .start();
            yes(System.nanoTime() - before < 5e9, "gave up in time");
            same(new Router.Route(Arm.CONTROL, false), router.route("u"), "unknown");
            thread.interrupt();
        }
    }

    private static Map<String, Object> view(long stage, String... metrics) {
        return Map.of(
                "state", "running",
                "stage", stage,
                "traffic_share", 0.5,
                "metrics", Arrays.stream(metrics).map(m -> Map.of("name", m)).toList());
    }

    private static void reports() throws Exception {
        decisionCounts();
        AtomicInteger fail = new AtomicInteger();
        double[] now = {0};
        Object[] view = {view(0, "b", "a")};
        try (Fake fake = new Fake(
                asked -> asked.method.equals("POST") && fail.getAndDecrement() > 0 ? 500 : view[0])) {
            RolloutReporter reporter = RolloutReporter.builder(fake.url, "r1", List.of("a", "b"))
                    .window(Duration.ofSeconds(10))
                    .retries(1, NONE)
                    .clock(() -> now[0])
                    .build();
            reporter.expose("x", Arm.CANDIDATE);
            reporter.expose("y", Arm.CONTROL);
            reporter.expose("both", Arm.CONTROL);
            reporter.expose("both", Arm.CANDIDATE);
            reporter.add("x", Map.of("a", 1, "b", true));
            reporter.add("x", Map.of("a", 2.0));
            reporter.add("nobody", Map.of("a", 1));
            same(2L, reporter.ignored(), "ignored");
            fails(ContractError.class, () -> reporter.add("x", Map.of("c", 1)));
            fails(ContractError.class, () -> reporter.add("x", Map.of("a", "1")));
            fails(ContractError.class, () -> reporter.add("x", Map.of("a", 1e51)));
            fails(ContractError.class, () -> reporter.add("x", Map.of("a", Double.NaN)));
            same(2, reporter.flush().pending(), "pending");
            now[0] = 10;
            fail.set(3);
            fails(ReportError.class, reporter::flush);
            same(
                    new RolloutReporter.Flushed(State.RUNNING, 0, 0.5, null, 1, 1, 0, 0),
                    reporter.flush(),
                    "flushed");
            List<Asked> sent = fake.posts(0);
            same(1, new HashSet<>(sent.stream().map(Asked::text).toList()).size(), "the same text, so it counts once");
            same(4, sent.size(), "tries");
            same(
                    Map.of("count", 1L, "total", List.of(1L, 3L), "total_squares", List.of(1L, 9L)),
                    sent.get(0).body.get("candidate"),
                    "candidate");
            same(
                    Map.of("count", 1L, "total", List.of(0L, 0L), "total_squares", List.of(0L, 0L)),
                    sent.get(0).body.get("control"),
                    "control");
            reporter.expose("x", Arm.CANDIDATE);
            same(3L, reporter.ignored(), "comes back after it was sent");
            same(0, reporter.flush().pending(), "not sent twice");
            reporter.expose("z", Arm.CONTROL);
            view[0] = view(1, "b", "a");
            same(1, reporter.flush().discarded(), "discarded");
            reporter.expose("z", Arm.CONTROL);
            same(4L, reporter.ignored(), "ignored");
            view[0] = view(1, "a");
            fails(ContractError.class, reporter::flush);
            view[0] = Map.of("state", "running");
            fails(ReportError.class, reporter::flush);
        }
    }

    private static void decisionCounts() throws Exception {
        Map<String, Object> view = new HashMap<>(view(0, "a"));
        view.put("decision_counts", true);
        try (Fake fake = new Fake(asked -> view)) {
            RolloutReporter reporter = RolloutReporter.builder(fake.url, "r1", List.of("a"))
                    .window(Duration.ZERO).build();
            reporter.expose("x", Arm.CANDIDATE);
            reporter.add("x", Map.of("a", 1));
            reporter.expose("x", Arm.CANDIDATE);
            reporter.add("x", Map.of("a", 2));
            reporter.expose("y", Arm.CONTROL);
            reporter.flush();
            var body = fake.posts(0).get(0).body;
            same(Map.of("count", 1L, "assigned", 1L, "total", List.of(3L), "total_squares", List.of(9L),
                        "decisions", 2L, "decision_squares", 4L, "decision_products", List.of(6L), "reported", 2L),
                    body.get("candidate"), "repeat decisions");
            Map<?, ?> control = (Map<?, ?>) body.get("control");
            same(1L, control.get("decisions"), "exposed");
            same(0L, control.get("reported"), "missing");
        }
    }

    private static void conflict() throws Exception {
        try (Fake fake = new Fake(asked -> asked.method.equals("POST") ? 409 : view(0, "a"))) {
            RolloutReporter reporter = RolloutReporter.builder(fake.url, "r1", List.of("a")).window(NONE).build();
            reporter.expose("x", Arm.CANDIDATE);
            same(409, fails(ReportError.class, reporter::flush).status(), "status");
            same(1, reporter.flush().discarded(), "discarded");
            same(1, fake.posts(0).size(), "sent only once");
        }
    }

    private static void refused() throws Exception {
        AtomicInteger posts = new AtomicInteger();
        try (Fake fake = new Fake(asked ->
                asked.method.equals("POST") && posts.getAndIncrement() == 0 ? 422 : view(0, "a"))) {
            RolloutReporter reporter = RolloutReporter.builder(fake.url, "r1", List.of("a")).window(NONE).build();
            reporter.expose("x", Arm.CANDIDATE);
            same(422, fails(ReportError.class, reporter::flush).status(), "status");
            reporter.expose("y", Arm.CONTROL);
            RolloutReporter.Flushed done = reporter.flush();
            same(1, done.discarded(), "discarded");
            same(1, done.sentControl(), "sent after it");
        }
    }

    private static void reportsFromThreads() throws Exception {
        try (Fake fake = new Fake(asked -> view(0, "a"))) {
            RolloutReporter reporter = RolloutReporter.builder(fake.url, "r1", List.of("a")).window(NONE).build();
            AtomicInteger next = new AtomicInteger();
            together(8, () -> {
                int me = next.getAndIncrement();
                for (int i = 0; i < 2000; i++) {
                    reporter.expose(me + "-" + i, i % 2 == 0 ? Arm.CANDIDATE : Arm.CONTROL);
                    if (i % 500 == 0) {
                        reporter.flush();
                    }
                }
            });
            reporter.flush();
            long sent = 0;
            for (Asked one : fake.posts(0)) {
                for (Arm arm : Arm.values()) {
                    sent += (Long) ((Map<?, ?>) one.body.get(arm.word)).get("count");
                }
            }
            same(16_000L, sent, "units sent");
        }
    }

    private static List<Path> files(Path folder) throws IOException {
        try (var all = Files.list(folder)) {
            return all.sorted().toList();
        }
    }

    private static void clean(Path folder) throws IOException {
        for (Path file : files(folder)) {
            Files.delete(file);
        }
        Files.delete(folder);
    }

    private static void logs() throws Exception {
        Path folder = Files.createTempDirectory("kit-");
        try (DecisionLogger logger = new DecisionLogger(folder)) {
            Map<String, Object> none = Map.of();
            Map<String, Object> empty = new HashMap<>();
            empty.put("x", null);
            fails(ContractError.class, () -> logger.logDecision("a", 0, none, null));
            fails(ContractError.class, () -> logger.logDecision("a", 1.1, none, null));
            fails(ContractError.class, () -> logger.logDecision("a", Double.NaN, none, null));
            fails(ContractError.class, () -> logger.logDecision("", 0.5, none, null));
            fails(ContractError.class, () -> logger.logDecision("a", 0.5, none, ""));
            fails(ContractError.class, () -> logger.logDecision("a", 0.5, empty, null));
            fails(ContractError.class, () -> logger.logDecision("a", 0.5, Map.of("x", Double.NaN), null));
            fails(ContractError.class, () -> logger.logDecision("a", 0.5, Map.of("x", "\ud800"), null));
            fails(ContractError.class, () -> logger.logDecision("a", 0.5, Map.of("x", List.of()), null));
            fails(ContractError.class, () -> logger.logOutcome("x", none));
            same(List.of(), files(folder), "no files");
        }
        clean(folder);
    }

    private static void interrupted() throws Exception {
        Path folder = Files.createTempDirectory("kit-");
        try (DecisionLogger logger = new DecisionLogger(folder)) {
            Thread.currentThread().interrupt();
            String id = logger.logDecision("a", 0.5, Map.of("x", 1), null);
            yes(Thread.interrupted(), "the interruption is kept for the caller");
            logger.logDecision("b", 0.5, Map.of("x", 1), "u");
            logger.logOutcome(id, Map.of("y", true));
            List<Path> files = files(folder);
            same(2, files.size(), "one file per kind");
            same(2, Files.readAllLines(files.get(0)).size(), "decisions");
        }
        clean(folder);
    }

    private static void json() throws Exception {
        String text = "{\"a\": [1, -2.5, 1e3, true, false, null, {}, []], \"\\u00e9\\n\\\"\": \"\\ud83d\\ude00\\u007f\"}";
        Map<String, Object> read = Json.readObject(text);
        same(Arrays.asList(1L, -2.5, 1000.0, true, false, null, Map.of(), List.of()), read.get("a"), "list");
        same("\ud83d\ude00\u007f", read.get("\u00e9\n\""), "string");
        same(text.replace("1e3", "1000"), Json.write(read), "written again");
        same("[0, 9007199254740991, 1.0E300, 0.1]", Json.write(List.of(-0.0, 9007199254740991.0, 1e300, 0.1)), "numbers");
        List<String> wrong = new ArrayList<>(List.of("", "{", "[1,]", "{\"a\" 1}", "01", "1.", "tru", "\"\\x\"", "\"\\u00g0\"", "1 2", "'a'", "NaN", "\"a"));
        wrong.add("[".repeat(100_000));
        for (String one : wrong) {
            fails(IllegalArgumentException.class, () -> Json.read(one));
        }
        fails(IllegalArgumentException.class, () -> Json.readObject("[]"));
    }
}
