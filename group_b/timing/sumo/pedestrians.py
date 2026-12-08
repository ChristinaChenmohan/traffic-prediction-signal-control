"""Increase walking speed for pedestrians already crossing when yellow begins."""

from pathlib import Path
import xml.etree.ElementTree as ET


class PedestrianClearance:
    def __init__(self, crossings, signal_id="J", running_speed=2.2):
        self.crossings = crossings
        self.signal_id = signal_id
        self.running_speed = running_speed
        self.runners = {}

    @classmethod
    def from_network(cls, network: Path, signal_id="J"):
        net = ET.parse(network).getroot()
        edges = {edge.get("id") for edge in net.findall("edge") if edge.get("function") == "crossing"}
        crossings = {
            connection.get("to"): int(connection.get("linkIndex"))
            for connection in net.findall("connection")
            if connection.get("to") in edges and connection.get("tl") == signal_id
        }
        if not crossings:
            raise ValueError(f"No controlled pedestrian crossings for {signal_id!r}.")
        return cls(crossings, signal_id)

    def step(self, sumo):
        state = sumo.trafficlight.getRedYellowGreenState(self.signal_id)
        if self.runners:
            live = set(sumo.person.getIDList())
            for person, (crossing, speed) in list(self.runners.items()):
                if person in live and sumo.person.getRoadID(person) == crossing:
                    continue
                if person in live:
                    sumo.person.setSpeed(person, speed)
                del self.runners[person]

        for crossing, index in self.crossings.items():
            if state[index] != "y":
                continue
            for person in sumo.edge.getLastStepPersonIDs(crossing):
                if person not in self.runners and sumo.person.getRoadID(person) == crossing:
                    speed = sumo.person.getMaxSpeed(person)
                    self.runners[person] = (crossing, speed)
                    sumo.person.setSpeed(person, max(speed, self.running_speed))
        sumo.simulationStep()

    def advance(self, sumo, end_time):
        while sumo.simulation.getTime() < end_time:
            self.step(sumo)
