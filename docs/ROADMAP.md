# Roadmap

Version 1 answered one question well: may this model go live? The work since removes the reasons why a team
could not use it. Version 2.8.0 has everything that is ticked below, except where it says "not released yet". Each milestone
closes a gap named in [COMPARISON.md](COMPARISON.md) or found while preparing real logs.

**No new extras for now.** Until a real team uses the core, work goes into the core: that its verdicts are right, and that
it is easy to start with. [SCOPE.md](SCOPE.md) says what is core and what is extra.

Two rules hold throughout: everything stays free and runs on your own computer, and nothing ships without a
test that fails when it breaks.

## 1. Any log, not only a perfect one

Today both files must be clean, comma-separated, with number features and rows in the same order.

- [x] Read JSON lines, tab and semicolon files, compressed files, folders and SQLite
- [x] Read the decision logs of Vowpal Wabbit and Azure Personalizer, which was retired in 2026
- [x] Turn text features into numbers, yes/no into 1/0, and nested probabilities into columns
- [x] Put a candidate file in the order of the log
- [x] The same in the dashboard's form

## 2. More than one opinion

One estimator can be wrong in a way it cannot see.

- [x] Clipped, switching and shrinking estimators, and the outcome model alone, next to the doubly robust one
- [x] Where they disagree, and what that means. In the report rather than a command of its own, which would let
  people look at a candidate without using one of the log's attempts
- [x] Published error rates for each, on data with a known answer
- [x] A chart of all opinions in the report

## 3. Verdicts that prove who issued them

- [x] Signed reports, and a check that needs only the public key
- [x] Other people must approve before a rollout starts. A setting of the project rather than of the policy, which
  the submitter writes
- [x] Policies kept as numbered versions, with what changed between them

## 4. Moving the traffic

Hindsight says what the share should be. Something has to send the users.

- [x] A small router that assigns users, follows the rollout and fails safe
- [x] Answers for feature-flag tools, through OpenFeature
- [x] Ready settings for nginx (2.7.0)
- [ ] The same for other common proxies. Not before a team asks for one
- [x] A check that the router really followed
- [x] Notice sooner when harm begins late in a long rollout (not released yet)
- [x] Hold a rollout while the new model cannot be reached (not released yet)

## 5. Other languages

- [x] The logging and rollout kit for JavaScript and TypeScript
- [x] The same for Java (2.6.0)
- [x] The same for Go (2.6.0)
- [x] One set of test cases that every kit must pass

## 6. After the rollout

- [x] Keep watching a finished rollout, and say when the model has aged (2.2.0)
- [x] Judge the same model again on a schedule, as new logs arrive (2.2.0)
- [x] A page per model: every verdict, rollout and limit it ever had

## 7. More than one server

- [x] PostgreSQL as a second store, with the same tests (2.3.0)
- [x] Several servers that share the work (2.4.0)
- [x] Sign-in through a company account, with OpenID Connect (2.5.0)

## Not planned

- Anything that needs a paid service or an outside key.
- A verdict without a stated error rate.
