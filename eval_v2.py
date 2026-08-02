from kaggle_environments import make
path = r"c:\Users\TEMP.stevefindjob.000\Desktop\kaggriculture\main.py"
for opp in ["starter", "random"]:
    monies = []
    for seed in range(3):
        env = make("kaggriculture", debug=True, configuration={"seed": seed})
        env.run([path, opp])
        final = env.steps[-1]
        farms = final[0].observation["farms"] if isinstance(final[0].observation, dict) else final[0].observation.farms
        monies.append((farms[0]["money"], farms[1]["money"]))
    avg0 = sum(m[0] for m in monies)/len(monies)
    avg1 = sum(m[1] for m in monies)/len(monies)
    print(f"vs {opp}: ours_avg={avg0:.0f} opp_avg={avg1:.0f} samples={monies}")
# self-play once
env = make("kaggriculture", debug=True)
env.run([path, path])
final = env.steps[-1]
farms = final[0].observation["farms"] if isinstance(final[0].observation, dict) else final[0].observation.farms
print(f"self: P0={farms[0]['money']} P1={farms[1]['money']}")