extends Node3D
## Visualizes a FasciaChain by dropping a small sphere at every simulated
## particle, since the demo has no rigged mesh/skeleton to drive yet.
## Adjust the FasciaChain node's exported properties (stiffness, damping,
## wind, max_angle_degrees, ...) live in the inspector to see the jiggle
## respond immediately.

@onready var chain: Node3D = $FasciaChain

var markers: Array[MeshInstance3D] = []

func _ready() -> void:
	var count := chain.get_particle_count()
	var mesh := SphereMesh.new()
	mesh.radius = 0.03
	mesh.height = 0.06
	for i in range(count):
		var marker := MeshInstance3D.new()
		marker.mesh = mesh
		add_child(marker)
		markers.append(marker)

func _process(_delta: float) -> void:
	for i in range(markers.size()):
		markers[i].global_position = chain.get_particle_position(i)
