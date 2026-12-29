# Two messages

Drafts for asking a [reviewer](review-request.md) and a [team](pilot-guide.md). Change them so that they sound like you,
and say why you write to this person or place. Read the rules of a community before you post there.

## To a reviewer

> **Subject: Is this confidence bound wrong? A request for a critical look**
>
> Hello,
>
> I am building Hindsight, a free, open-source tool (MIT licence). It reads the logged decisions of an old model and says
> whether a new one is safe enough for a small rollout: approve, block, or not enough evidence. The method is a doubly
> robust estimate with a jackknife over users.
>
> Its newest part is a confidence bound for rare failures and very uneven costs. It is an approximation. In my
> simulations it still fails in some cases with costs or revenue. Testers also found failures with yes/no results.
> Version 2.10.0 repairs nearly all that they found, and there may be others. I have no proof, and no statistician has looked
> at it. I wrote the code with the help of an AI assistant, which is one more reason to ask a person who knows the
> field.
>
> Would you read two pages and tell me where it breaks? They name the five weakest assumptions and five questions:
> https://github.com/hamizmohd/Hindsight/blob/main/docs/pilot/review-request.md
>
> My guess is 20 minutes for reading, and one or two hours if you want to look into the first question. One sentence, such
> as "assumption 1 fails when …", would already help. I cannot pay for it. No company uses Hindsight in production yet,
> so nothing depends on a quick answer.
>
> Thank you,
> [your name]

## To a team

> **Subject: Would you test a free tool against your own A/B tests?**
>
> Hello,
>
> I am building Hindsight, a free, open-source tool (MIT licence). From decisions that your system already logged, it
> predicts whether a new model would do better, before any customer sees it.
>
> No company uses it in production yet, and I am looking for the first team to test it. For four weeks it would only
> watch: it judges models that you are testing anyway, and then you compare its verdicts with your real A/B results. It
> decides nothing, changes nothing in your live system, and your data stays on your computers.
>
> It fits only if your system sometimes tries other actions by chance and logs the probability of each choice. If it does
> not, please ignore this message.
>
> My guess is about two to three working days for one person, spread over the four weeks. Nobody has done it yet, so that
> may be wrong. You get an early look at whether your logs can replace some of your tests. It may also turn out that
> Hindsight is wrong or of no use to you, and I would want to know that just as much. There is no support contract, but I
> would help you myself.
>
> The plan, what counts as a failure, and how to remove everything:
> https://github.com/hamizmohd/Hindsight/blob/main/docs/pilot/pilot-guide.md
>
> Would you like to try it, or do you know a team that might?
>
> Thank you,
> [your name]
