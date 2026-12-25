# Related work and what is new

## Traffic conflicts and surrogate safety measures

Crashes are rare, so road safety is often studied through *traffic conflicts*: moments in which two road users would collide unless one of them reacts. The classic measure is **time-to-collision (TTC)** [1], the time until a collision if both keep their speed and direction; post-encroachment time (PET) and deceleration-based measures are the other common families. Arun et al. [2] reviewed 386 studies of conflict measures at intersections from 2010–2019 and found that the thresholds used vary with the traffic environment and the application, that conflict measures are rarely validated against crashes, and that suitable measures for vulnerable road users are lacking. We use TTC with thresholds of 1.5 s and 2.0 s, as in the Swedish technique and FHWA's assessment (see [`problem_definition.md`](problem_definition.md)), and our results support their point: a TTC-based reference counts normal braking in queues as conflicts.

## Predicting conflicts in real time

Formosa et al. [3] predicted conflicts in real time with a deep neural network from traffic variables and surrogate measures, with the conflicts extracted from video. Zhang et al. [4] predicted pedestrian–vehicle conflicts at signalized intersections 2 s ahead with an LSTM. Both treat the conflict as a *class* to predict. We predict *trajectories* and derive the conflict from them, so a warning comes with the paths that cause it, and the same predictor can be used for any conflict definition.

Lefèvre et al. [5] surveyed motion prediction for risk assessment in intelligent vehicles and divided it into physics-based, manoeuvre-based and interaction-aware models. They point out the trade-off between the completeness of the model and real-time constraints, and that the choice of risk measure depends on the motion model. Our comparison is exactly between a physics-based model (constant velocity, constant acceleration) and an interaction-aware one (attention over neighbours), with the real-time cost measured.

## Trajectory prediction

Social LSTM [6] gave every pedestrian an LSTM and shared hidden states between neighbours; Social GAN [7] added a generative model for several possible futures; Trajectron++ [8] combined a graph of road users of different types with dynamically feasible outputs. For vehicles, Mercat et al. [9] used multi-head attention over the surrounding vehicles. Our chosen model follows this line in a small form: a GRU over the history [10] and attention [11] over the 8 nearest road users, 311,140 parameters, one future.

Schöller et al. [12] showed that a well-tuned constant velocity model can match or beat neural models for pedestrians, and that networks can learn priors of the scene that do not transfer. We therefore compared every learned model with tuned physics baselines and on an intersection never used for training (test B), and reported a check on FI-only models, which do *not* transfer to TI.

## Red-light running and the signal

Red-light running is a common cause of angle crashes at signalized intersections, and two engineering answers are well known: lengthening the all-red interval for everyone, and *dynamic all-red extension*, which holds all directions on red only when a detector predicts that an approaching vehicle will enter after red. Classic systems predict this from loop or radar detectors upstream of the stop line, with speed and distance rules. Our hold works the same way, but the prediction comes from the learned trajectory model fed by a camera above the intersection, and it is tested in a simulator built on the TI layout (`notebooks/15_signal_simulation.ipynb`). The car-following model of the simulated vehicles is the Intelligent Driver Model [16].

For pedestrians the same idea is in use in the United Kingdom: at a Puffin crossing an on-crossing detector extends the all-red clearance period while pedestrians are still on the crossing, up to a preset maximum [17], and clearance times are designed for a walking speed of 1.2 m/s [18]. Our scenario E applies the hold to a pedestrian at an intersection, with the predicted path from the camera in place of a dedicated detector, and decides before the cars' green instead of during a fixed clearance period.

## Drone datasets of intersections

Drone datasets give the trajectories of all road users in view. inD [13] covers four unsignalized German intersections; SinD [14] a signalized intersection in Tianjin with traffic light states. FLUID [15], which we use, has three signalized intersections with signal timings and annotated conflicts. We found and documented several problems in it that change results: positions smoothed with a centred filter (0.4 s of the future at "now"), velocity columns that are wrong in part of the tracks, boxes larger than the vehicles, and conflict annotations of which only 10 of 69 match a TTC event ([`data/README.md`](../data/README.md)).

## What is new in this project

1. **Warnings from a learned predictor measured against a TTC reference, with the reason for the result.** The model predicts trajectories 24–29 % better than the best physics model, but detects fewer reference conflicts. We show why: the reference counts moments when TTC *under constant velocity* is low, many of which are normal braking; 80 % of the model's warnings concern pairs that really came within 2 m, against 40 % for constant velocity. This is an argument for conflict definitions based on what actually happened.
2. **The look-ahead in a public dataset, and a live system without it.** FLUID's smoothed positions contain 0.4 s of the future. We trained and measured the model on raw positions as well (still 23–31 % better than physics), chose a filter that uses only the past on validation, and ran the whole warning loop frame by frame as a live system would: 5 ms per frame, with the same predictions as the evaluation code.
3. **A test protocol written before the results.** Selection rules were written down before the experiments, every experiment changes one thing against a named reference with 3 seeds, the learned models were measured on the tests once, and the SHA-256 of the tested weights is in the repository. Negative results (signal state, flat neighbour list, FI-only models, the warning goals) are reported as such.
4. **From a prediction to an action.** The predictions drive an all-red hold for predicted red-light runners and for pedestrians still on the crossing. In a simulator on the TI layout the hold turns a collision with a runner into a 28.7 m gap and keeps a late pedestrian 6.1 m from the car that would have hit them. In ordinary traffic the learned model holds the signal for nothing about as long as constant acceleration with stop (84 and 86 s per hour) and far less than constant velocity (221 s), so this step works with good physics too.
5. **Data quality as a result.** The problems found in FLUID, including tracking errors that create reference conflicts (3 of 13 on the test recording involve a "car" with a box of 13.7–17.6 m), are documented and handled in the code, so others using the dataset can avoid them.

## References

1. Hayward, J. C. (1972). Near-miss determination through use of a scale of danger. *Highway Research Record*, 384, 24–34.
2. Arun, A., Haque, M. M., Washington, S., Sayed, T., Mannering, F. (2021). A systematic review of traffic conflict-based safety measures with a focus on application context. *Analytic Methods in Accident Research*, 32, 100185. https://doi.org/10.1016/j.amar.2021.100185
3. Formosa, N., Quddus, M., Ison, S., Abdel-Aty, M., Yuan, J. (2020). Predicting real-time traffic conflicts using deep learning. *Accident Analysis & Prevention*, 136, 105429. https://doi.org/10.1016/j.aap.2019.105429
4. Zhang, S., Abdel-Aty, M., Cai, Q., Li, P., Ugan, J. (2020). Prediction of pedestrian-vehicle conflicts at signalized intersections based on long short-term memory neural network. *Accident Analysis & Prevention*, 148.
5. Lefèvre, S., Vasquez, D., Laugier, C. (2014). A survey on motion prediction and risk assessment for intelligent vehicles. *ROBOMECH Journal*, 1, 1. https://doi.org/10.1186/s40648-014-0001-z
6. Alahi, A., Goel, K., Ramanathan, V., Robicquet, A., Fei-Fei, L., Savarese, S. (2016). Social LSTM: Human trajectory prediction in crowded spaces. *CVPR 2016*.
7. Gupta, A., Johnson, J., Fei-Fei, L., Savarese, S., Alahi, A. (2018). Social GAN: Socially acceptable trajectories with generative adversarial networks. *CVPR 2018*.
8. Salzmann, T., Ivanovic, B., Chakravarty, P., Pavone, M. (2020). Trajectron++: Dynamically-feasible trajectory forecasting with heterogeneous data. *ECCV 2020*. https://arxiv.org/abs/2001.03093
9. Mercat, J., Gilles, T., El Zoghby, N., Sandou, G., Beauvois, D., Pita Gil, G. (2020). Multi-head attention for multi-modal joint vehicle motion forecasting. *ICRA 2020*, 9638–9644. https://doi.org/10.1109/ICRA40945.2020.9197340
10. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *EMNLP 2014*.
11. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., Polosukhin, I. (2017). Attention is all you need. *NeurIPS 2017*.
12. Schöller, C., Aravantinos, V., Lay, F., Knoll, A. (2020). What the constant velocity model can teach us about pedestrian motion prediction. *IEEE Robotics and Automation Letters*, 5(2), 1696–1703. https://arxiv.org/abs/1903.07933
13. Bock, J., Krajewski, R., Moers, T., Runde, S., Vater, L., Eckstein, L. (2020). The inD dataset: A drone dataset of naturalistic road user trajectories at German intersections. *IEEE Intelligent Vehicles Symposium (IV) 2020*. https://arxiv.org/abs/1911.07602
14. Xu, Y., Shao, W., Li, J., Yang, K., Wang, W., Huang, H., Lv, C., Wang, H. (2022). SIND: A drone dataset at signalized intersection in China. *IEEE ITSC 2022*, 2471–2478. https://doi.org/10.1109/ITSC55140.2022.9921959
15. Chen, Y., Wu, Z., Zheng, G., Wu, X., Xu, L., Tang, H., He, Z., Zeng, H. (2025). FLUID: A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories. arXiv:2509.00497. https://doi.org/10.6084/m9.figshare.29974954
16. Treiber, M., Hennecke, A., Helbing, D. (2000). Congested traffic states in empirical observations and microscopic simulations. *Physical Review E*, 62(2), 1805–1824. https://doi.org/10.1103/PhysRevE.62.1805
17. Department for Transport (2001). *Puffin Pedestrian Crossing*. Traffic Advisory Leaflet 1/01. https://tsrgd.co.uk/pdf/tal/2001/tal-1-01.pdf
18. Department for Transport (2005). *Pedestrian Facilities at Signal-Controlled Junctions*. Traffic Advisory Leaflet 5/05. https://tsrgd.co.uk/pdf/tal/2005/tal-5-05_4.pdf
