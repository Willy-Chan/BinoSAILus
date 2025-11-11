# Project

1. We first get a bunch of historical data from the same region
2.      We plot trajectories of historical boats in that region. This is the "foundation" q-model that we have and gives the DQN generalized patterns of what ships do in this region.
3.      for trajectory... for (src, dst, action)... compute loss(predicted, actual_action)

Phase 2:
1. Now we fine-tune with actual q-learning, so the boat doesn't have to explore as much. 



ME IN ENVIRONMENT
    [lat, lon, vel_x, vel_y, wind_x, wind_y, dst, (optional: current, other shit as well from API)] -> int: (degree/"heading")

    PRETRAIN ON HISTORICAL DATA IN SAME AREA

    THROW THAT SHIT INTO ENV AND Q-LEARN UNTIL CONVERGENCE (rip out HeuristicSailboatPolicy and replace it with q-learning function instead)

    0, 22.5, 45, 67.5..... 15 actions, 15 q-values for each.