import bpy as b,json,os,math
from mathutils import Vector as V
b.ops.wm.read_factory_settings(use_empty=True)
D=b.data;s=b.context.scene
def put(n,d):
 o=D.objects.new(n,d);s.collection.objects.link(o);return o
def uvpos(q):return V((q[0],-q[2],q[1]))/4
bones,skin=json.load(open('rig.json'));src=json.load(open('layers.json'))
rig=put('Rowan',D.armatures.new('Humanoid'));b.context.view_layer.objects.active=rig;rig.select_set(True);rig.data.display_type='OCTAHEDRAL'
b.ops.object.mode_set(mode='EDIT')
for n,(parent,a,c) in bones.items():
 e=rig.data.edit_bones.new(n);e.head=V(a)*.01;e.tail=V(c)*.01
 if parent:e.parent=rig.data.edit_bones[parent]
b.ops.object.mode_set(mode='OBJECT')
m=D.materials.new('Woodland • Rowan');t=m.node_tree;bs=t.nodes.get('Principled BSDF');bs.inputs['Roughness'].default_value=.86
im=t.nodes.new('ShaderNodeTexImage');im.location=(-440,200);im.image=D.images.load(os.path.abspath('Base.png'));im.image.pack();im.interpolation='Closest';t.links.new(im.outputs[0],bs.inputs[0])
for raw in src['elements']:
 n=raw['name'];me=D.meshes.new(n);o=put(n,me);o.parent=rig
 fs=list(raw['faces'].values());me.from_pydata([uvpos(q)+uvpos(raw['origin']) for q in raw['vertices'].values()],[],[[int(k[1:]) for k in f['vertices']] for f in fs])
 assert not me.validate()
 me.materials.append(m);l=me.uv_layers.new();l.data.foreach_set('uv',[a for f in fs for k in f['vertices'] for u,v in [f['uv'][k]] for a in (u/256,1-v/256)])
 for i,wt in enumerate(skin[n]):
  for bone,w in ({wt:1} if isinstance(wt,str) else wt).items():
   assert bone in bones
   (o.vertex_groups.get(bone) or o.vertex_groups.new(name=bone)).add([i],w,'REPLACE')
 o.modifiers.new('Skin','ARMATURE').object=rig;o.select_set(True)
from mathutils import Matrix
s.frame_start=1;s.frame_end=25
def rot(n,degrees,axis):
 b.context.view_layer.update();p=rig.pose.bones[n];v=p.head.copy()
 p.matrix=Matrix.Translation(v)@Matrix.Rotation(math.radians(degrees),4,axis)@Matrix.Translation(-v)@p.matrix
def key(n,frame):
 p=rig.pose.bones[n];p.rotation_mode='QUATERNION';p.keyframe_insert('rotation_quaternion',frame=frame)
for sign,L in [(1,'.L'),(-1,'.R')]:
 for i,n in enumerate(['Index','Middle','Ring','Little']):
  for j,delta in enumerate([[3,59,57],[2,57,60],[3,60,58],[6,70,52]][i]):
   k=n+str(j+1)+L
   key(k,1);key(k,25);rot(k,sign*delta,'Y');key(k,13)
 for t in ['Thumb','Thumb tip']:
  k=t+L;key(k,1);key(k,25)
  if t=='Thumb':
   rot(k,sign*24,'Y');rot(k,19,'X')
  else:
   rot(k,sign*6,'Y');rot(k,38,'X')
  key(k,13)
rig.animation_data.action.name='Grip'
s.frame_set(1)


face=D.objects['Face']
basis=face.shape_key_add(name='Basis',from_mix=False)
s.frame_end=96
for name,delta in json.load(open('morphs.json')).items():
 k=face.shape_key_add(name=name,from_mix=False)
 for i,v in delta.items():k.data[int(i)].co+=V((v[0],-v[2],v[1]))*(10.5/256)
 track={
 'eyeBlink':[(9,0),(12,1),(14,1),(17,0),(73,0),(76,1),(79,0)],
 'lookLeft':[(5,0),(10,1),(23,1),(30,0)],
 'lookRight':[(27,0),(33,1),(43,1),(48,0)],
 'browOuterUp':[(14,0),(22,1 if name.endswith('Left') else .5),(30,0),(45,0),(52,1),(67,0)],
 'browDown':[(30,0),(36,1),(44,0)],
 'jawOpen':[(43,0),(48,.36),(51,.1),(55,1),(60,0),(65,.53),(70,0)],
 'mouthPucker':[(43,0),(48,1),(52,0)],
 'mouthSmile':[(59,0),(68,1),(84,1),(95,0)]}
 for frame,val in [(1,0)]+next(v for key,v in track.items() if name.startswith(key))+[(96,0)]:
  k.value=val;k.keyframe_insert('value',frame=frame)
face.data.shape_keys.animation_data.action.name='Expressions'
for f,txt in [(1,'Rest'),(12,'Blink'),(22,'Glance'),(36,'Focus'),(48,'O'),(55,'Ah'),(68,'Smile'),(76,'Happy')]:s.timeline_markers.new(txt,frame=f)
s.frame_set(1)

slots=json.load(open('slots.json'))
collections={}
for n in sorted(set(slots.values())):
 col=D.collections.new(n);s.collection.children.link(col);collections[n]=col
for n,slot in slots.items():
 o=D.objects[n];s.collection.objects.unlink(o);collections[slot].objects.link(o)
def outfit(on):
 for n,col in collections.items():
  enabled=(n in ['Head','Hair','Hands','Shared joints']) or ((n in ['Outfit','Jewelry'])==on)
  b.context.view_layer.layer_collection.children[n].exclude=not enabled
 b.context.view_layer.update()
for on in (True,False):
 outfit(on)
 b.ops.object.select_all(action='SELECT')
 rig.select_set(True)
 b.ops.export_scene.gltf(filepath=os.path.abspath('Rowan'+(' Expressions Outfit.glb' if on else ' Expressions.glb')),export_format='GLB',use_selection=True,export_animations=True,export_animation_mode="ACTIVE_ACTIONS")
def look(o,p,q):
 o.location=p;o.rotation_euler=(V(q)-V(p)).to_track_quat('-Z','Y').to_euler()
cam=put('Portrait',D.cameras.new('Portrait'));cam.data.type='ORTHO';cam.data.ortho_scale=2.22;s.camera=cam
def view(p):look(cam,p,(0,0,.91))
view((1.75,-6,1.93))
s.world=D.worlds.new('Sky');s.world.node_tree.nodes.get('Background').inputs[0].default_value=(.32,.45,.51,1)
for n,p,c,E in [('Key',(-2,-3,4),(1,.81,.65),240),('Fill',(3,-2,2),(.61,.86,1),90),('Rim',(0,2,3),(1,.75,.41),250)]:
 o=put(n,D.lights.new(n,'AREA'));look(o,p,(0,0,1));o.data.energy=E;o.data.color=c;o.data.size=2.5
s.render.engine='CYCLES';s.cycles.samples=20;s.cycles.use_denoising=False;s.view_settings.view_transform='Khronos PBR Neutral';s.render.resolution_x=496;s.render.resolution_y=620;s.render.resolution_percentage=100
for area in b.context.screen.areas:
 if area.type=='VIEW_3D':
  sp=area.spaces.active;sp.shading.type='MATERIAL';sp.overlay.show_overlays=False;sp.region_3d.view_perspective='CAMERA';sp.region_3d.view_distance=2;sp.region_3d.view_location=(0,0,.9)
b.ops.object.select_all(action='DESELECT');rig.select_set(True)
b.context.preferences.filepaths.save_version=0

b.context.view_layer.objects.active=face;rig.select_set(False);face.select_set(True);face.active_shape_key_index=1
for area in b.context.screen.areas:
 if area.type=='PROPERTIES':area.spaces.active.context='DATA'
def portrait(x=1):
 cam.data.ortho_scale=.79;look(cam,(x,-6,2.15),(0,0,1.537))
portrait()
s.render.resolution_x=s.render.resolution_y=480
b.ops.wm.save_as_mainfile(filepath=os.path.abspath(rig.name+' Expressions.blend'))
s.cycles.samples=6
for f in [1,12,22,36,48,55,68,76]:
 s.frame_set(f)
 if f==68:portrait(4)
 if f==76:portrait(0)
 s.render.filepath=os.path.abspath(str(f)+'.png');b.ops.render.render(write_still=True)
