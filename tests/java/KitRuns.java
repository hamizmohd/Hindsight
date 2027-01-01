// Run by test_kits.py and test_watching.py: the Java kit in the places that real services use it.
import io.github.hamizmohd.hindsight.DecisionLogger;
import io.github.hamizmohd.hindsight.Explorer;
import io.github.hamizmohd.hindsight.RolloutReporter;
import io.github.hamizmohd.hindsight.Router;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;
import java.time.Duration;
import java.time.Instant;
import java.util.List;
import java.util.Map;

public final class KitRuns {
    public static void main(String[] args) throws Exception {
        switch (args[0]) {
            case "log" -> log(Path.of(args[1]));
            case "service" -> service(args[1], args[2], args[3], args[4], args[5], args[6]);
            default -> watch(args[1], args[2], args[3], args[4], args[5], args[6]);
        }
    }

    private static void log(Path folder) {
        Explorer explorer = Explorer.builder(List.of("a", "b")).build();
        try (DecisionLogger logger = new DecisionLogger(folder)) {
            for (int i = 0; i < 50; i++) {
                Explorer.Choice chosen = explorer.choose(Map.of("a", i % 3, "b", 1));
                String id = logger.logDecision(
                        chosen.action(),
                        chosen.propensity(),
                        Map.of("big", 1L << 60, "half", i / 2.0, "city", "Z\u00fcrich"),
                        "u" + i,
                        null,
                        Instant.ofEpochSecond(100 + i));
                logger.logOutcome(id, Map.of("clicked", i % 2 == 0), Instant.ofEpochSecond(101 + i));
            }
        }
    }

    private static Router router(String url, String id, String key) {
        return Router.builder(url, id).key(key).name("java").warn(m -> {}).start();
    }

    private static void service(String url, String id, String metric, String other, String routerKey, String key)
            throws Exception {
        // A busy test computer may answer late. If no answer comes at all, the test shows why.
        Router router = Router.builder(url, id)
                .key(routerKey)
                .name("java")
                .timeout(Duration.ofSeconds(30))
                .warn(System.err::println)
                .start();
        RolloutReporter reporter = RolloutReporter.builder(url, id, List.of(metric, other))
                .window(Duration.ZERO)
                .key(key)
                .build();
        reporter.flush();
        for (int i = 0; i < 1000; i++) {
            Router.Route route = router.route("u" + i);
            if (!route.counts()) {
                throw new IllegalStateException("not counted");
            }
            reporter.expose("u" + i, route.arm());
            reporter.add("u" + i, Map.of(metric, i % 2, other, 0));
        }
        RolloutReporter.Flushed sent = reporter.flush();
        router.look();
        HttpResponse<String> stop = HttpClient.newHttpClient()
                .send(
                        HttpRequest.newBuilder(URI.create(url + "/api/rollouts/" + id + "/abort"))
                                .version(HttpClient.Version.HTTP_1_1)
                                .header("Content-Type", "application/json")
                                .header("Authorization", "Bearer " + key)
                                .POST(HttpRequest.BodyPublishers.ofString("{\"reason\":\"x\"}"))
                                .build(),
                        HttpResponse.BodyHandlers.ofString());
        if (stop.statusCode() != 200) {
            throw new IllegalStateException(stop.body());
        }
        router.look();
        router.close();
        System.out.printf(
                "{\"candidate\": %d, \"control\": %d, \"state\": \"%s\", \"arm\": \"%s\"}%n",
                sent.sentCandidate(), sent.sentControl(), router.state(), router.route("u1").arm());
    }

    private static void watch(String url, String id, String metric, String other, String routerKey, String key) {
        StringBuilder sent = new StringBuilder();
        Router router = router(url, id, routerKey);
        RolloutReporter reporter = RolloutReporter.builder(url, id, List.of(metric, other))
                .window(Duration.ZERO)
                .key(key)
                .build();
        for (int visit = 0; visit < 3; visit++) {
            for (int i = 0; i < 2500; i++) {
                Router.Route route = router.route("u" + i);
                if (!route.counts()) {
                    throw new IllegalStateException("not counted");
                }
                reporter.expose("u" + i, route.arm());
                reporter.add("u" + i, Map.of(metric, 0, other, 0));
            }
            RolloutReporter.Flushed done = reporter.flush();
            sent.append(visit == 0 ? "" : ", ")
                    .append(List.of(done.sentCandidate(), done.sentControl(), done.stage()));
        }
        double share = router.share();
        router.close();
        System.out.println("{\"sent\": [" + sent + "], \"share\": " + share + "}");
    }
}
