# Hindsight for Java

The same kit as `hindsight.sdk` and `hindsight.router` in Python, for Java 17 or newer. It has no dependencies.
It is not on Maven Central. Build it from this folder:

```
mvn -f hindsight/kits/java install
```

```xml
<dependency>
  <groupId>io.github.hamizmohd</groupId>
  <artifactId>hindsight-kit</artifactId>
  <version>2.10.2</version>
</dependency>
```

Or copy the folder `src/main/java/io` into your own sources.

```java
import io.github.hamizmohd.hindsight.*;

// Before a new model exists: log every decision with its true probability.
Explorer explorer = Explorer.builder(List.of("small", "large")).epsilon(0.1).build();
DecisionLogger logger = new DecisionLogger(Path.of("decisions"));
Explorer.Choice choice = explorer.choose(Map.of("small", 0.2, "large", 0.7));
String id = logger.logDecision(choice.action(), choice.propensity(), Map.of("basket", 41.5), user.id());
logger.logOutcome(id, Map.of("converted", true)); // when it happens

// During a rollout: send each user to a model, and report what happened.
Router router = Router.builder("https://hindsight.example.com", rolloutId)
    .key(System.getenv("ROUTER_KEY")).name("shop").start(); // once, when the service starts
RolloutReporter reporter = RolloutReporter.builder("https://hindsight.example.com", rolloutId, List.of("converted"))
    .window(Duration.ofDays(1)).key(System.getenv("REPORTER_KEY")).build();
Router.Route route = router.route(user.id()); // never throws, never waits for the network
if (route.counts()) reporter.expose(user.id(), route.arm());
reporter.add(user.id(), Map.of("converted", 1));
reporter.flush(); // every few minutes, for example from a scheduled task
router.close(); // when the service ends
```

- Many threads can share each of these objects. Make one of each when the service starts.
- `flush` waits for the server and throws `ReportError` if it cannot be reached. Call it again. Only
  results that the server refused as impossible are lost, and count as discarded.
- The router writes one line per change to the system logger `hindsight`. `.warn(...)` sends it somewhere else.

`DecisionLogger` writes the files that the Python kit reads. Join them into a log with
`hindsight.sdk.DecisionLogger("decisions").export(...)`.

A user meets the same model in every kit. `kits/cases` holds the cases that each kit must pass. To run them here:

```
javac -encoding UTF-8 -d out $(find src -name "*.java")
java -cp out io.github.hamizmohd.hindsight.KitTest ../cases
```

For servers advertising `decision_counts`, record every counted exposure
before executing the model. Send one complete result for each, including
known zeros for every metric. Reconcile against durable assignments before
flushing. Missing results can pause traffic. See the
[reporting contract](../../docs/INTEGRATION.md#6-roll-out-gradually).
