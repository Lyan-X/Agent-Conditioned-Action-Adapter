# Recorded agent tool turns

These are selected actual G4 outputs. Both tool cases use the same initial scene, current instruction and robot state. The assignment registry changes between the paired calls. The model was prompted to invoke the registered tool.

## 000_far_tool

Generated call

```text
<tool_call>
<function=lookup_assignment>
<parameter=order_id>
current
</parameter>
</function>
</tool_call>
```

Executed function arguments

```json
{
  "order_id": "current"
}
```

Returned result

```json
{
  "assigned_bowl": "farther from the plate"
}
```

Replay input SHA-256

`5f93b32505c91ab849f31247e03bcdcf578daa012e5b18563348acf2d898594c`

Tool-return token span [411, 427], selected layers 8, 16, 24, 32.

## 000_near_tool

Generated call

```text
<tool_call>
<function=lookup_assignment>
<parameter=order_id>
current
</parameter>
</function>
</tool_call>
```

Executed function arguments

```json
{
  "order_id": "current"
}
```

Returned result

```json
{
  "assigned_bowl": "closer to the plate"
}
```

Replay input SHA-256

`690c8654477aa3cfc625e9791520dafd659f869ca05aaf7ccaecb65c52f5e373`

Tool-return token span [411, 427], selected layers 8, 16, 24, 32.

## 000_far_history

Generated call

```text
<tool_call>
<function=inspect_bowl>
<parameter=descriptor>
farther from the plate
</parameter>
</function>
</tool_call>
```

Executed function arguments

```json
{
  "descriptor": "farther from the plate"
}
```

Returned result

```json
{
  "inspection": "complete",
  "inspected_bowl": "farther from the plate"
}
```

Replay input SHA-256

`f3220d20abfc0e4733058b03abf425efaaddc43705739f5cb18c1a37472f990d`

Tool-return token span [412, 435], selected layers 8, 16, 24, 32.

## 000_near_history

Generated call

```text
<tool_call>
<function=inspect_bowl>
<parameter=descriptor>
black bowl closer to the plate
</parameter>
</function>
</tool_call>
```

Executed function arguments

```json
{
  "descriptor": "black bowl closer to the plate"
}
```

Returned result

```json
{
  "inspection": "complete",
  "inspected_bowl": "closer to the plate"
}
```

Replay input SHA-256

`1826111047b0e105317f787cce3a07302349649811c0309c848fb09bedc51906`

Tool-return token span [413, 436], selected layers 8, 16, 24, 32.

The history cases include an earlier inspection turn before the current instruction. The exact selected positions and original records are in the [G4 evidence](runs/G4_20261216_tool_examples.json).
